"""
Target drone controller (PX4 Instance 1, MAVLink UDP 14541).

Takes off to TARGET_ALT, waits for the "GO" signal from the Oracle or VLA client
(UDP 5559), and then executes evasive maneuvers (Lissajous curves, random jinking,
or stop-and-go) while broadcasting its world NED position on UDP 5557 for data collection.
"""

import json
import math
import os
import random
import socket
import time

from pymavlink import mavutil

# Supported modes: "lissajous", "jinking", "stop_and_go", or "random" (switches every 18-28 s)
TARGET_MODE = os.getenv("TARGET_MODE", "random")
MAX_TARGET_SPEED = float(os.getenv("MAX_TARGET_SPEED", "1.4"))  # m/s

# Spawn offset relative to the Interceptor in PX4 Local NED coordinates
# (Gazebo ENU pose "8,0,0.5" = 8 m East -> NED x=0, y=+8)
OFFSET_X = 0.0
OFFSET_Y = 8.0

TARGET_ALT = 8.0  # Matches Interceptor start altitude (8 m)


def send_pos_setpoint(mav, x: float, y: float, z: float, yaw: float = 0.0) -> None:
    mav.mav.set_position_target_local_ned_send(
        0,
        mav.target_system,
        mav.target_component,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED,
        0b0000101111111000,  # Position + Yaw active
        x, y, z,
        0, 0, 0,
        0, 0, 0,
        yaw, 0,
    )


def main() -> None:
    print("[TARGET] Connecting to target drone on UDP 14541...")
    mav = mavutil.mavlink_connection("udpin:0.0.0.0:14541")
    mav.wait_heartbeat()
    print(f"[TARGET] Heartbeat received (SysID: {mav.target_system})")

    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    go_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    go_sock.bind(("0.0.0.0", 5559))
    go_sock.setblocking(False)
    go_received = False

    # 1. Pre-stream offboard setpoints (PX4 requires setpoints before switching to Offboard)
    for _ in range(15):
        send_pos_setpoint(mav, 0.0, 0.0, -TARGET_ALT)
        time.sleep(0.05)

    # 2. Wait until both Armed and Offboard mode (custom_mode = 6) are active
    print("[TARGET] Waiting for preflight checks, arming, and Offboard mode...")
    armed = False
    in_offboard = False
    while not (armed and in_offboard):
        send_pos_setpoint(mav, 0.0, 0.0, -TARGET_ALT)

        if not in_offboard:
            mav.mav.command_long_send(
                mav.target_system,
                mav.target_component,
                mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                0,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                6, 0, 0, 0, 0, 0,
            )
        if not armed:
            mav.mav.command_long_send(
                mav.target_system,
                mav.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0, 1, 0, 0, 0, 0, 0, 0,
            )

        msg = mav.recv_match(type="HEARTBEAT", blocking=False)
        if msg:
            armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            in_offboard = ((msg.custom_mode >> 16) & 0xFF) == 6
        time.sleep(0.1)

    print(
        f"[TARGET] Armed & Offboard active! Climbing to {TARGET_ALT:.0f} m "
        f"(mode={TARGET_MODE}, max_speed={MAX_TARGET_SPEED:.1f} m/s)..."
    )

    cur_pos = {"x": 0.0, "y": 0.0, "z": 0.0}
    cmd_pos = [0.0, 0.0, -TARGET_ALT]
    sim_t = 0.0
    hover_start = None
    maneuver_start = None

    # State for randomized evasive maneuvers
    mode = None
    mode_start = 0.0
    mode_duration = 0.0
    params = {}
    jink_target = [0.0, 0.0, -TARGET_ALT]
    last_jink_t = -10.0

    while True:
        while True:
            msg = mav.recv_match(type="LOCAL_POSITION_NED", blocking=False)
            if not msg:
                break
            cur_pos["x"] = msg.x
            cur_pos["y"] = msg.y
            cur_pos["z"] = msg.z
            sim_t = msg.time_boot_ms / 1000.0  # PX4 simulation clock

            telem = {
                "x": msg.x + OFFSET_X,
                "y": msg.y + OFFSET_Y,
                "z": msg.z,
            }
            payload = json.dumps(telem).encode()
            tx_sock.sendto(payload, ("127.0.0.1", 5557))
            # Mirror target telemetry to dedicated eval port (5567) for closed-loop benchmarking
            tx_sock.sendto(payload, ("127.0.0.1", 5567))

        # Check for GO signal from Oracle or VLA client
        try:
            data, _ = go_sock.recvfrom(16)
            if data == b"GO":
                go_received = True
        except BlockingIOError:
            pass

        # Phase 1: Takeoff to TARGET_ALT
        if hover_start is None:
            send_pos_setpoint(mav, 0.0, 0.0, -TARGET_ALT)
            if abs(cur_pos["z"] - (-TARGET_ALT)) < 0.8:
                hover_start = sim_t
                print("[TARGET] Target altitude reached. Waiting for Interceptor GO signal...")

        # Phase 2: Wait until both drones are at altitude (30 s fallback so target waits for VLA warmup)
        elif maneuver_start is None:
            send_pos_setpoint(mav, 0.0, 0.0, -TARGET_ALT)
            if go_received or (sim_t - hover_start) >= 30.0:
                maneuver_start = sim_t
                cmd_pos = [0.0, 0.0, -TARGET_ALT]
                print("[TARGET] Both drones ready -> starting evasive maneuvers!")

        # Phase 3: Controlled evasive trajectories
        else:
            t_mode = sim_t - mode_start
            if mode is None or t_mode >= mode_duration:
                if TARGET_MODE != "random":
                    mode = TARGET_MODE
                    mode_duration = 9999.0
                else:
                    mode = random.choice(["lissajous", "jinking", "stop_and_go"])
                    mode_duration = random.uniform(18.0, 28.0)

                mode_start = sim_t
                t_mode = 0.0
                params = {
                    "ax": random.uniform(6.0, 10.0),
                    "ay": random.uniform(6.0, 10.0),
                    "fx": random.uniform(0.10, 0.16),
                    "fy": random.uniform(0.12, 0.20),
                    "az": random.uniform(0.4, 0.8),
                }
                last_jink_t = -10.0
                print(f"[TARGET] New maneuver mode: {mode} (duration: {mode_duration:.1f} s)")

            if mode == "lissajous":
                tx = params["ax"] * math.sin(params["fx"] * t_mode)
                ty = params["ay"] * math.sin(params["fy"] * t_mode)
                tz = -TARGET_ALT + params["az"] * math.sin(0.18 * t_mode)

            elif mode == "jinking":
                if (sim_t - last_jink_t) >= 6.0:
                    last_jink_t = sim_t
                    jink_target = [
                        random.uniform(-8.0, 8.0),
                        random.uniform(-8.0, 8.0),
                        -TARGET_ALT + random.uniform(-0.6, 0.6),
                    ]
                tx, ty, tz = jink_target

            else:  # stop_and_go
                if int(t_mode) % 10 < 4:
                    tx, ty, tz = cmd_pos[0], cmd_pos[1], -TARGET_ALT
                else:
                    tx = params["ax"] * math.sin(0.08 * t_mode)
                    ty = params["ay"] * math.cos(0.08 * t_mode)
                    tz = -TARGET_ALT

            # Rate-limit setpoint jumps to prevent aggressive PX4 sprints on mode transitions
            dx, dy, dz = tx - cmd_pos[0], ty - cmd_pos[1], tz - cmd_pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            max_step = MAX_TARGET_SPEED * 0.05  # 20 Hz loop
            if dist > max_step and dist > 1e-6:
                scale = max_step / dist
                cmd_pos[0] += dx * scale
                cmd_pos[1] += dy * scale
                cmd_pos[2] += dz * scale
            else:
                cmd_pos = [tx, ty, tz]

            send_pos_setpoint(mav, cmd_pos[0], cmd_pos[1], cmd_pos[2])

        time.sleep(0.05)  # 20 Hz


if __name__ == "__main__":
    main()
