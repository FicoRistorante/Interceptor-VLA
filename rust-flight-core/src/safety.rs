use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct VelocityCommand {
    pub vx: f32,       // m/s body-forward
    pub vy: f32,       // m/s body-right
    pub vz: f32,       // m/s world-down (NED: negative = climb)
    pub yaw_rate: f32, // rad/s (positive = clockwise / right)
}

impl Default for VelocityCommand {
    fn default() -> Self {
        Self {
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            yaw_rate: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct DronePosition {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32, // rad (NED: 0 = North, +pi/2 = East)
}

/// Hard safety envelope applied to every incoming high-level velocity command.
pub struct SafetyFilter {
    pub max_xy_speed: f32,
    pub max_z_speed: f32,
    pub max_yaw_rate: f32,
    pub min_altitude: f32, // positive meters above ground
    pub max_altitude: f32,
    pub max_radius: f32,
}

impl Default for SafetyFilter {
    fn default() -> Self {
        Self {
            max_xy_speed: 12.0,
            max_z_speed: 5.0,
            max_yaw_rate: 2.5,
            min_altitude: 2.5,
            max_altitude: 50.0,
            max_radius: 150.0,
        }
    }
}

impl SafetyFilter {
    pub fn apply(&self, mut cmd: VelocityCommand, pos: DronePosition) -> VelocityCommand {
        // 1. Clamp horizontal velocity vector magnitude
        let xy_speed = (cmd.vx * cmd.vx + cmd.vy * cmd.vy).sqrt();
        if xy_speed > self.max_xy_speed {
            let scale = self.max_xy_speed / xy_speed;
            cmd.vx *= scale;
            cmd.vy *= scale;
        }

        // 2. Clamp vertical velocity and yaw rate
        cmd.vz = cmd.vz.clamp(-self.max_z_speed, self.max_z_speed);
        cmd.yaw_rate = cmd.yaw_rate.clamp(-self.max_yaw_rate, self.max_yaw_rate);

        // 3. Altitude geofence (NED: altitude = -pos.z)
        let altitude = -pos.z;
        if altitude < self.min_altitude && cmd.vz > 0.0 {
            // Too low and trying to descend further -> block descent
            cmd.vz = 0.0;
        }
        if altitude > self.max_altitude && cmd.vz < 0.0 {
            // Too high and trying to climb further -> block climb
            cmd.vz = 0.0;
        }

        // 4. Horizontal radius geofence around origin (rotate body XY into NED world frame)
        let dist_xy = (pos.x * pos.x + pos.y * pos.y).sqrt();
        if dist_xy > self.max_radius {
            let (sy, cy) = pos.yaw.sin_cos();
            let vx_ned = cmd.vx * cy - cmd.vy * sy;
            let vy_ned = cmd.vx * sy + cmd.vy * cy;
            // Block horizontal motion if the world velocity vector points further outward
            let dot = pos.x * vx_ned + pos.y * vy_ned;
            if dot > 0.0 {
                cmd.vx = 0.0;
                cmd.vy = 0.0;
            }
        }

        cmd
    }
}
