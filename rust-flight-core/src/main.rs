mod safety;

use std::env;
use std::net::UdpSocket;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mavlink::common::{
    AttitudeTargetTypemask, MavCmd, MavFrame, MavMessage, MavModeFlag, PositionTargetTypemask,
    COMMAND_LONG_DATA, SET_ATTITUDE_TARGET_DATA, SET_POSITION_TARGET_LOCAL_NED_DATA,
};
use mavlink::MavHeader;
use safety::{DronePosition, SafetyFilter, VelocityCommand};
use serde::{Deserialize, Serialize};

const TARGET_ALT: f32 = 8.0;
const CTRL_HZ: u64 = 50; // 50 Hz local control loop for stable CTBR tracking
const WATCHDOG_TIMEOUT_SECS: f32 = 1.0;

#[derive(Debug, Clone, Default, Serialize)]
struct TelemetryState {
    sim_time: f32,
    x: f32,
    y: f32,
    z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    roll: f32,
    pitch: f32,
    yaw: f32,
    yaw_rate: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct VelocityCmd {
    vx: f32,
    vy: f32,
    vz: f32,
    yaw_rate: f32,
}

#[derive(Debug, Clone)]
struct SharedCommand {
    cmd: VelocityCmd,
    last_rx: Option<Instant>,
}

/// Collective Thrust and Body Rates (CTBR) velocity-tracking controller.
struct CtbrController {
    t_hover: f32,
    kv_xy: f32,
    kv_z: f32,
    ki_z: f32,
    k_att: f32,
    z_int: f32,
}

impl CtbrController {
    fn new(t_hover: f32) -> Self {
        Self {
            t_hover,
            kv_xy: 1.8,
            kv_z: 3.5,
            ki_z: 1.5,
            k_att: 4.5,
            z_int: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z_int = 0.0;
    }

    fn compute(&mut self, cmd: &VelocityCmd, state: &TelemetryState, dt: f32) -> (f32, f32, f32, f32) {
        let g = 9.81_f32;
        let (sy, cy) = state.yaw.sin_cos();

        // 1. Rotate body-frame horizontal velocity command into NED world frame
        let vx_des = cmd.vx * cy - cmd.vy * sy;
        let vy_des = cmd.vx * sy + cmd.vy * cy;

        // 2. Desired acceleration in NED (with PI control on z to prevent altitude drift)
        let ez = cmd.vz - state.vz;
        self.z_int = (self.z_int + ez * dt).clamp(-4.0, 4.0);

        let ax_des = self.kv_xy * (vx_des - state.vx);
        let ay_des = self.kv_xy * (vy_des - state.vy);
        let az_des = (self.kv_z * ez + self.ki_z * self.z_int - g).min(-2.0);

        // 3. Normalized collective thrust [0.15 .. 0.95]
        let a_norm = (ax_des * ax_des + ay_des * ay_des + az_des * az_des).sqrt();
        let thrust = (a_norm / g * self.t_hover).clamp(0.15, 0.95);

        // 4. Desired body tilt angles (roll / pitch)
        let a_fwd = ax_des * cy + ay_des * sy;
        let a_right = -ax_des * sy + ay_des * cy;

        // Limit tilt to 15 deg so the rigidly-mounted 45 deg VFOV camera never pitches
        // so far down during acceleration that the target exits the top of the frame.
        let max_tilt = 15.0_f32.to_radians();
        let pitch_des = (-a_fwd).atan2(-az_des).clamp(-max_tilt, max_tilt);
        let roll_des = a_right
            .atan2((a_fwd * a_fwd + az_des * az_des).sqrt())
            .clamp(-max_tilt, max_tilt);

        // 5. Proportional attitude-rate commands
        let wx = (self.k_att * (roll_des - state.roll)).clamp(-3.0, 3.0);
        let wy = (self.k_att * (pitch_des - state.pitch)).clamp(-3.0, 3.0);
        let wz = cmd.yaw_rate.clamp(-2.5, 2.5);

        (thrust, wx, wy, wz)
    }
}

fn send_pos_setpoint(
    mav: &Arc<Box<dyn mavlink::MavConnection<MavMessage> + Send + Sync>>,
    x: f32,
    y: f32,
    z: f32,
    yaw: f32,
) {
    let mask = PositionTargetTypemask::POSITION_TARGET_TYPEMASK_VX_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_VY_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_VZ_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_AX_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_AY_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_AZ_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_YAW_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE;

    let msg = MavMessage::SET_POSITION_TARGET_LOCAL_NED(SET_POSITION_TARGET_LOCAL_NED_DATA {
        time_boot_ms: 0,
        target_system: 1,
        target_component: 1,
        coordinate_frame: MavFrame::MAV_FRAME_LOCAL_NED,
        type_mask: mask,
        x,
        y,
        z,
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        afx: 0.0,
        afy: 0.0,
        afz: 0.0,
        yaw,
        yaw_rate: 0.0,
    });
    let _ = mav.send(&MavHeader::default(), &msg);
}

fn send_vel_setpoint_body(
    mav: &Arc<Box<dyn mavlink::MavConnection<MavMessage> + Send + Sync>>,
    vx: f32,
    vy: f32,
    vz: f32,
    yaw_rate: f32,
) {
    let mask = PositionTargetTypemask::POSITION_TARGET_TYPEMASK_X_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_Y_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_Z_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_AX_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_AY_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_AZ_IGNORE
        | PositionTargetTypemask::POSITION_TARGET_TYPEMASK_YAW_IGNORE;

    let msg = MavMessage::SET_POSITION_TARGET_LOCAL_NED(SET_POSITION_TARGET_LOCAL_NED_DATA {
        time_boot_ms: 0,
        target_system: 1,
        target_component: 1,
        coordinate_frame: MavFrame::MAV_FRAME_BODY_NED,
        type_mask: mask,
        x: 0.0,
        y: 0.0,
        z: 0.0,
        vx,
        vy,
        vz,
        afx: 0.0,
        afy: 0.0,
        afz: 0.0,
        yaw: 0.0,
        yaw_rate,
    });
    let _ = mav.send(&MavHeader::default(), &msg);
}

fn send_ctbr_setpoint(
    mav: &Arc<Box<dyn mavlink::MavConnection<MavMessage> + Send + Sync>>,
    thrust: f32,
    wx: f32,
    wy: f32,
    wz: f32,
) {
    let msg = MavMessage::SET_ATTITUDE_TARGET(SET_ATTITUDE_TARGET_DATA {
        time_boot_ms: 0,
        target_system: 1,
        target_component: 1,
        type_mask: AttitudeTargetTypemask::ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE,
        q: [1.0, 0.0, 0.0, 0.0],
        body_roll_rate: wx,
        body_pitch_rate: wy,
        body_yaw_rate: wz,
        thrust,
    });
    let _ = mav.send(&MavHeader::default(), &msg);
}

fn send_arm_and_offboard(mav: &Arc<Box<dyn mavlink::MavConnection<MavMessage> + Send + Sync>>) {
    let offboard = MavMessage::COMMAND_LONG(COMMAND_LONG_DATA {
        target_system: 1,
        target_component: 1,
        command: MavCmd::MAV_CMD_DO_SET_MODE,
        confirmation: 0,
        param1: MavModeFlag::MAV_MODE_FLAG_CUSTOM_MODE_ENABLED.bits() as f32,
        param2: 6.0, // PX4 Offboard Mode
        param3: 0.0,
        param4: 0.0,
        param5: 0.0,
        param6: 0.0,
        param7: 0.0,
    });
    let _ = mav.send(&MavHeader::default(), &offboard);

    let arm = MavMessage::COMMAND_LONG(COMMAND_LONG_DATA {
        target_system: 1,
        target_component: 1,
        command: MavCmd::MAV_CMD_COMPONENT_ARM_DISARM,
        confirmation: 0,
        param1: 1.0,
        param2: 0.0,
        param3: 0.0,
        param4: 0.0,
        param5: 0.0,
        param6: 0.0,
        param7: 0.0,
    });
    let _ = mav.send(&MavHeader::default(), &arm);
}

fn main() {
    let mav_addr = env::var("MAVLINK_ADDR").unwrap_or_else(|_| "udpin:0.0.0.0:14540".to_string());
    let control_mode = env::var("CONTROL_MODE")
        .unwrap_or_else(|_| "ctbr".to_string())
        .to_lowercase();
    let t_hover: f32 = env::var("T_HOVER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.71);

    println!(
        "[CORE] Starting Rust Flight Core | MAVLink: {} | Mode: {} | T_hover: {:.2}",
        mav_addr, control_mode, t_hover
    );

    let mav: Arc<Box<dyn mavlink::MavConnection<MavMessage> + Send + Sync>> = Arc::new(
        mavlink::connect::<MavMessage>(&mav_addr).expect("Failed to connect to MAVLink"),
    );

    let telem_state = Arc::new(Mutex::new(TelemetryState::default()));
    let flight_status = Arc::new(Mutex::new((false, false))); // (armed, in_offboard)
    let shared_cmd = Arc::new(Mutex::new(SharedCommand {
        cmd: VelocityCmd {
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            yaw_rate: 0.0,
        },
        last_rx: None,
    }));

    // Thread 1: MAVLink RX & telemetry forwarding to UDP 5556
    {
        let mav_rx = Arc::clone(&mav);
        let telem_rx = Arc::clone(&telem_state);
        let status_rx = Arc::clone(&flight_status);

        thread::spawn(move || {
            let tx_sock = UdpSocket::bind("0.0.0.0:0").expect("Failed to bind UDP TX socket");
            loop {
                if let Ok((_header, msg)) = mav_rx.recv() {
                    match msg {
                        MavMessage::LOCAL_POSITION_NED(d) => {
                            let snapshot = {
                                let mut s = telem_rx.lock().unwrap();
                                s.sim_time = d.time_boot_ms as f32 / 1000.0;
                                s.x = d.x;
                                s.y = d.y;
                                s.z = d.z;
                                s.vx = d.vx;
                                s.vy = d.vy;
                                s.vz = d.vz;
                                s.clone()
                            };
                            if let Ok(json) = serde_json::to_string(&snapshot) {
                                let _ = tx_sock.send_to(json.as_bytes(), "127.0.0.1:5556");
                                // Mirror telemetry to dedicated eval port (5566) for closed-loop benchmarking
                                let _ = tx_sock.send_to(json.as_bytes(), "127.0.0.1:5566");
                            }
                        }
                        MavMessage::ATTITUDE(d) => {
                            let mut s = telem_rx.lock().unwrap();
                            s.roll = d.roll;
                            s.pitch = d.pitch;
                            s.yaw = d.yaw;
                            s.yaw_rate = d.yawspeed;
                        }
                        MavMessage::HEARTBEAT(hb) => {
                            let armed = hb
                                .base_mode
                                .contains(MavModeFlag::MAV_MODE_FLAG_SAFETY_ARMED);
                            let in_offboard = ((hb.custom_mode >> 16) & 0xFF) == 6;
                            let mut st = status_rx.lock().unwrap();
                            *st = (armed, in_offboard);
                        }
                        _ => {}
                    }
                }
            }
        });
    }

    // Thread 2: UDP 5555 command receiver (from Oracle or VLA Client)
    {
        let cmd_rx = Arc::clone(&shared_cmd);
        thread::spawn(move || {
            let rx_sock = UdpSocket::bind("0.0.0.0:5555").expect("Failed to bind UDP 5555");
            let mut buf = [0u8; 2048];
            loop {
                if let Ok((n, _)) = rx_sock.recv_from(&mut buf) {
                    if let Ok(cmd) = serde_json::from_slice::<VelocityCmd>(&buf[..n]) {
                        let mut guard = cmd_rx.lock().unwrap();
                        guard.cmd = cmd;
                        guard.last_rx = Some(Instant::now());
                    }
                }
            }
        });
    }

    // 1. Pre-stream offboard setpoints (required by PX4 before switching to Offboard mode)
    for _ in 0..20 {
        send_pos_setpoint(&mav, 0.0, 0.0, -TARGET_ALT, 0.0);
        thread::sleep(Duration::from_millis(50));
    }

    // 2. Main 50 Hz control loop
    let mut ctbr = CtbrController::new(t_hover);
    let safety_filter = SafetyFilter::default();
    let mut takeoff_complete = false;
    let mut last_arm_attempt = Instant::now() - Duration::from_secs(2);
    let mut last_loop = Instant::now();
    let loop_period = Duration::from_millis(1000 / CTRL_HZ);

    loop {
        let now = Instant::now();
        let dt = (now - last_loop).as_secs_f32().clamp(0.005, 0.05);
        last_loop = now;

        let (armed, in_offboard) = *flight_status.lock().unwrap();
        let state = telem_state.lock().unwrap().clone();

        // Phase 1: Enforce arming & Offboard mode
        if !(armed && in_offboard) {
            send_pos_setpoint(&mav, 0.0, 0.0, -TARGET_ALT, 0.0);
            if now.duration_since(last_arm_attempt) >= Duration::from_millis(500) {
                send_arm_and_offboard(&mav);
                last_arm_attempt = now;
            }
            ctbr.reset();
            thread::sleep(loop_period);
            continue;
        }

        // Phase 2: Safe position-controlled takeoff to TARGET_ALT
        if !takeoff_complete {
            send_pos_setpoint(&mav, 0.0, 0.0, -TARGET_ALT, 0.0);
            if (state.z - (-TARGET_ALT)).abs() < 0.8 {
                takeoff_complete = true;
                println!(
                    "[CORE] Target altitude ({:.0} m) reached -> {} control armed.",
                    TARGET_ALT, control_mode
                );
            }
            ctbr.reset();
            thread::sleep(loop_period);
            continue;
        }

        // Phase 3: Active tracking with watchdog & hard safety filter
        let (active_cmd, cmd_fresh) = {
            let guard = shared_cmd.lock().unwrap();
            let fresh = guard
                .last_rx
                .map(|t| now.duration_since(t).as_secs_f32() <= WATCHDOG_TIMEOUT_SECS)
                .unwrap_or(false);
            (guard.cmd.clone(), fresh)
        };

        if !cmd_fresh {
            // Watchdog fallback: hold zero velocity in place
            send_vel_setpoint_body(&mav, 0.0, 0.0, 0.0, 0.0);
            ctbr.reset();
        } else {
            // Enforce speed limits, altitude bounds, and horizontal radius geofence
            let filtered = safety_filter.apply(
                VelocityCommand {
                    vx: active_cmd.vx,
                    vy: active_cmd.vy,
                    vz: active_cmd.vz,
                    yaw_rate: active_cmd.yaw_rate,
                },
                DronePosition {
                    x: state.x,
                    y: state.y,
                    z: state.z,
                    yaw: state.yaw,
                },
            );
            let safe_cmd = VelocityCmd {
                vx: filtered.vx,
                vy: filtered.vy,
                vz: filtered.vz,
                yaw_rate: filtered.yaw_rate,
            };

            if control_mode == "ctbr" {
                let (thrust, wx, wy, wz) = ctbr.compute(&safe_cmd, &state, dt);
                send_ctbr_setpoint(&mav, thrust, wx, wy, wz);
            } else {
                send_vel_setpoint_body(
                    &mav,
                    safe_cmd.vx,
                    safe_cmd.vy,
                    safe_cmd.vz,
                    safe_cmd.yaw_rate,
                );
            }
        }

        thread::sleep(loop_period);
    }
}
