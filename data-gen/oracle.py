"""
Geometric Lead-Pursuit Oracle & Asynchronous Dataset Recorder.

Runs at 20 Hz to control the Interceptor drone using ground-truth telemetry from
both drones (UDP 5556 & 5557), while recording synchronized 5 Hz RGB camera frames
(TCP 5558), proprioception, and expert action labels to `metadata.jsonl`.
"""

import json
import math
import os
import queue
import random
import socket
import struct
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================
@dataclass(frozen=True)
class Config:
    # Paths & recording
    dataset_dir: str = os.getenv("DATASET_DIR", "/workspace/data-gen/episode_002")
    max_frames: int = int(os.getenv("MAX_FRAMES", "5000"))  # 0 = unlimited
    record_hz: float = 5.0
    ctrl_hz: float = 20.0
    jpeg_quality: int = 90

    # Flight & intercept parameters (NED coordinates: negative z = altitude)
    target_alt: float = 8.0
    min_alt: float = 2.5          # Hard floor limit (meters above ground)
    desired_dist: float = 4.0     # Stand-off distance (4 m gives wide FOV margin during maneuvers)

    # Command limits (within model_vla.py ACTION_SCALES = [6.0, 6.0, 2.5, 2.5])
    max_vx: float = 4.0
    max_vy: float = 4.0
    max_vz: float = 2.5
    max_yaw_rate: float = 2.5

    # Controller gains
    kp_pos: float = 1.4           # Smooth approach gain (avoids violent pitch-down dives)
    kd_pos: float = 0.15          # Closing-speed damping for steady tracking
    kp_z: float = 2.6             # Tight altitude lock to target height
    kp_yaw: float = 3.2           # Fast yaw centering during lateral jinks
    kd_los: float = 1.0           # Line-of-sight rate feedforward
    max_lead_time: float = 0.6    # Maximum lead prediction horizon (s)

    # Horizontal collision avoidance (well below desired_dist)
    coll_dist_hard: float = 1.2   # Immediate horizontal repulsion below 1.2 m
    coll_dist_ttc: float = 1.8    # TTC-based repulsion below 1.8 m
    coll_ttc_thresh: float = 0.7  # Time-to-collision threshold (s)

    # Camera field of view (x500_mono_cam: ~60 deg H / 45 deg V)
    hfov_rad: float = math.radians(60.0)
    vfov_rad: float = math.radians(45.0)
    fov_loss_debounce: float = 0.5
    search_yaw_rate: float = 1.4

    # DAgger-style perturbations (exec_cmd perturbed, oracle_cmd kept as clean label)
    enable_perturb: bool = os.getenv("ENABLE_PERTURB", "1") == "1"

    # Network ports
    cmd_port: int = 5555
    int_telem_port: int = 5556
    tgt_telem_port: int = 5557
    cam_host: str = os.getenv("CAM_HOST", "127.0.0.1")
    cam_port: int = int(os.getenv("CAM_PORT", "5558"))
    go_port: int = 5559


# ==========================================
# MATH HELPERS
# ==========================================
def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def wrap_angle(angle: float) -> float:
    """Wraps an angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def world_to_body_xy(wx: float, wy: float, yaw: float) -> tuple[float, float]:
    """Transforms a 2D NED world vector into the drone body frame (forward, right)."""
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return wx * cy + wy * sy, -wx * sy + wy * cy


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    """Reads exactly `n` bytes from a TCP socket, returning None on disconnect."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


# ==========================================
# BACKGROUND THREADS (CAMERA & DISK I/O)
# ==========================================
class CameraReader:
    """Continuously reads raw RGB frames from gz_cam_bridge over TCP."""

    def __init__(self, host: str, port: int):
        self._host = host
        self._port = port
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _run(self) -> None:
        while not self._stop.is_set():
            sock = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(5.0)
                sock.connect((self._host, self._port))
                print(f"[CAMERA] Connected to TCP {self._host}:{self._port}")

                while not self._stop.is_set():
                    header = recv_exact(sock, 12)
                    if header is None:
                        break
                    width, height, data_size = struct.unpack("<III", header)
                    payload = recv_exact(sock, data_size)
                    if payload is None:
                        break

                    if data_size == width * height * 3:
                        rgb = np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3))
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    elif data_size == width * height:
                        gray = np.frombuffer(payload, dtype=np.uint8).reshape((height, width))
                        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    else:
                        continue

                    with self._lock:
                        self._frame = bgr
            except Exception as e:
                if not self._stop.is_set():
                    print(f"[CAMERA] Waiting for camera bridge on TCP {self._port} ({e})...")
                    time.sleep(1.0)
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass


class DatasetWriter:
    """Writes JPEG images and metadata.jsonl asynchronously so the 20 Hz loop never blocks."""

    def __init__(self, dataset_dir: str, jpeg_quality: int = 90):
        self._img_dir = os.path.join(dataset_dir, "images")
        self._meta_path = os.path.join(dataset_dir, "metadata.jsonl")
        self._jpeg_quality = jpeg_quality
        os.makedirs(self._img_dir, exist_ok=True)

        self._queue: queue.Queue = queue.Queue(maxsize=256)
        # Open with "w" so re-runs never append duplicate step indices into an existing file
        self._meta_file = open(self._meta_path, "w", buffering=1)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, img_name: str, frame: np.ndarray, record: dict) -> None:
        try:
            self._queue.put_nowait((img_name, frame, record))
        except queue.Full:
            print("[WRITER] WARNING: Write queue full, dropping frame!")

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5.0)
        self._meta_file.close()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            img_name, frame, record = item
            img_path = os.path.join(self._img_dir, img_name)
            cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
            self._meta_file.write(json.dumps(record) + "\n")


# ==========================================
# GEOMETRIC LEAD-PURSUIT ORACLE
# ==========================================
class LeadPursuitOracle:
    """Computes body-XY velocity, world-Z velocity, and yaw-rate commands for the Interceptor."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._fov_lost_since: float | None = None
        # Remembers the last direction in which the target exited the FOV.
        # Keeps search labels physically causal instead of leaking ground-truth yaw_err
        # (which would produce contradictory +1.4 / -1.4 labels for empty-sky frames).
        self._last_seen_dir: float = 1.0

    def check_in_fov(self, int_state: dict, tgt_pos: dict, now: float) -> bool:
        dx = tgt_pos["x"] - int_state["x"]
        dy = tgt_pos["y"] - int_state["y"]
        dz = tgt_pos["z"] - int_state["z"]
        dist_xy = math.hypot(dx, dy)

        if dist_xy < 1.0:
            raw_in_fov = True
        else:
            bearing = math.atan2(dy, dx)
            rel_yaw = abs(wrap_angle(bearing - int_state["yaw"]))
            elev = math.atan2(-dz, dist_xy)
            rel_pitch = abs(elev - int_state["pitch"])
            raw_in_fov = (
                rel_yaw <= self.cfg.hfov_rad * 0.55
                and rel_pitch <= self.cfg.vfov_rad * 0.70
            )

        if raw_in_fov:
            self._fov_lost_since = None
            return True

        if self._fov_lost_since is None:
            self._fov_lost_since = now
        return (now - self._fov_lost_since) < self.cfg.fov_loss_debounce

    def compute_command(
        self, int_state: dict, tgt_pos: dict, tgt_vel: dict, in_fov: bool
    ) -> dict:
        cfg = self.cfg
        dx_now = tgt_pos["x"] - int_state["x"]
        dy_now = tgt_pos["y"] - int_state["y"]
        dist_xy = math.hypot(dx_now, dy_now)

        bearing = math.atan2(dy_now, dx_now)
        yaw_err = wrap_angle(bearing - int_state["yaw"])

        # --- SEARCH MODE (target outside camera FOV) ---
        if not in_fov:
            search_dir = self._last_seen_dir
            safe_z = min(tgt_pos["z"], -cfg.min_alt)
            vz_hold = clamp(cfg.kp_z * (safe_z - int_state["z"]), -cfg.max_vz, cfg.max_vz)
            return {
                "vx": 0.0,
                "vy": 0.0,
                "vz": self._apply_floor_guard(int_state["z"], vz_hold),
                "yaw_rate": search_dir * cfg.search_yaw_rate,
            }

        # Update causal search direction while the target is visible
        if abs(yaw_err) > 0.05:
            self._last_seen_dir = 1.0 if yaw_err > 0.0 else -1.0

        # --- LEAD PURSUIT ---
        t_lead = clamp(dist_xy / max(cfg.max_vx, 1.0), 0.0, cfg.max_lead_time)
        pred_x = tgt_pos["x"] + tgt_vel["vx"] * t_lead
        pred_y = tgt_pos["y"] + tgt_vel["vy"] * t_lead
        pred_z = min(tgt_pos["z"] + tgt_vel["vz"] * t_lead, -cfg.min_alt)

        dx_lead = pred_x - int_state["x"]
        dy_lead = pred_y - int_state["y"]
        dz_lead = pred_z - int_state["z"]
        dist_lead = math.hypot(dx_lead, dy_lead)

        if dist_lead > 1e-3:
            ux = dx_lead / dist_lead
            uy = dy_lead / dist_lead
            err_dist = dist_xy - cfg.desired_dist
        else:
            ux, uy, err_dist = 0.0, 0.0, 0.0

        closing_speed = (
            (int_state["vx"] - tgt_vel["vx"]) * ux
            + (int_state["vy"] - tgt_vel["vy"]) * uy
        )
        v_approach = cfg.kp_pos * err_dist - cfg.kd_pos * closing_speed

        vx_world = v_approach * ux + tgt_vel["vx"]
        vy_world = v_approach * uy + tgt_vel["vy"]
        vz_world = cfg.kp_z * dz_lead + tgt_vel["vz"]

        # --- COLLISION AVOIDANCE (horizontal repulsion only) ---
        u_now_x = dx_now / max(dist_xy, 1e-3)
        u_now_y = dy_now / max(dist_xy, 1e-3)
        closing_now = (
            (int_state["vx"] - tgt_vel["vx"]) * u_now_x
            + (int_state["vy"] - tgt_vel["vy"]) * u_now_y
        )
        ttc = dist_xy / closing_now if closing_now > 0.2 else 99.0

        if (dist_xy < cfg.coll_dist_ttc and ttc < cfg.coll_ttc_thresh) or (
            dist_xy < cfg.coll_dist_hard
        ):
            repulse = clamp(
                (cfg.coll_dist_ttc - dist_xy) * 3.0 + max(0.0, closing_now),
                1.5,
                cfg.max_vx,
            )
            vx_world = -u_now_x * repulse - u_now_y * 1.2
            vy_world = -u_now_y * repulse + u_now_x * 1.2

        vx_body, vy_body = world_to_body_xy(vx_world, vy_world, int_state["yaw"])

        # --- YAW CONTROL (proportional bearing error + line-of-sight rate feedforward) ---
        rel_vx = tgt_vel["vx"] - int_state["vx"]
        rel_vy = tgt_vel["vy"] - int_state["vy"]
        los_rate = (dx_now * rel_vy - dy_now * rel_vx) / max(dist_xy * dist_xy, 1.0)
        yaw_rate = cfg.kp_yaw * yaw_err + cfg.kd_los * los_rate

        # --- HARD FLOOR GUARD ---
        vz_safe = self._apply_floor_guard(int_state["z"], vz_world)

        return {
            "vx": clamp(vx_body, -cfg.max_vx, cfg.max_vx),
            "vy": clamp(vy_body, -cfg.max_vy, cfg.max_vy),
            "vz": clamp(vz_safe, -cfg.max_vz, cfg.max_vz),
            "yaw_rate": clamp(yaw_rate, -cfg.max_yaw_rate, cfg.max_yaw_rate),
        }

    def _apply_floor_guard(self, current_z: float, vz_cmd: float) -> float:
        """Prevents descending below `min_alt` in NED coordinates (+z = down)."""
        floor_z = -self.cfg.min_alt
        if current_z > floor_z:
            return min(vz_cmd, -1.2)
        if current_z > (floor_z - 0.5) and vz_cmd > 0.0:
            return 0.0
        return vz_cmd


# ==========================================
# UDP HELPERS
# ==========================================
def drain_latest_json(sock: socket.socket) -> dict | None:
    """Drains the UDP receive buffer and returns only the newest JSON packet."""
    latest = None
    while True:
        try:
            data, _ = sock.recvfrom(4096)
            latest = json.loads(data.decode())
        except BlockingIOError:
            break
        except Exception:
            break
    return latest


# ==========================================
# MAIN LOOP
# ==========================================
def main() -> None:
    cfg = Config()
    print(f"[ORACLE] Dataset directory: {os.path.abspath(cfg.dataset_dir)}")
    print(
        f"[ORACLE] MAX_FRAMES={cfg.max_frames} | DESIRED_DIST={cfg.desired_dist}m | "
        f"MIN_ALT={cfg.min_alt}m | PERTURB={cfg.enable_perturb}"
    )

    camera = CameraReader(cfg.cam_host, cfg.cam_port)
    writer = DatasetWriter(cfg.dataset_dir, cfg.jpeg_quality)
    oracle = LeadPursuitOracle(cfg)

    camera.start()
    writer.start()

    cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    go_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    int_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    int_sock.bind(("0.0.0.0", cfg.int_telem_port))
    int_sock.setblocking(False)

    tgt_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tgt_sock.bind(("0.0.0.0", cfg.tgt_telem_port))
    tgt_sock.setblocking(False)

    int_state = {
        "sim_time": 0.0,
        "x": 0.0, "y": 0.0, "z": 0.0,
        "vx": 0.0, "vy": 0.0, "vz": 0.0,
        "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "yaw_rate": 0.0,
        "ready": False,
    }
    tgt_pos = {"x": 0.0, "y": 8.0, "z": -cfg.target_alt, "ready": False}
    tgt_vel = {"vx": 0.0, "vy": 0.0, "vz": 0.0}
    prev_tgt: dict | None = None
    prev_tgt_t: float | None = None

    go_sent = False
    step = 0
    ctrl_period = 1.0 / cfg.ctrl_hz
    record_period = 1.0 / cfg.record_hz
    last_record_t = 0.0
    last_cam_warn_t = 0.0

    now_mono = time.monotonic()
    next_perturb_t = now_mono + random.uniform(18.0, 30.0)
    perturb_end_t = 0.0
    perturb_dir = 1.0

    print(f"[ORACLE] Waiting for telemetry (UDP {cfg.int_telem_port}/{cfg.tgt_telem_port})...")

    try:
        while True:
            loop_start = time.monotonic()

            # 1. Read latest Interceptor telemetry
            latest_int = drain_latest_json(int_sock)
            if latest_int is not None:
                int_state.update(latest_int)
                int_state["ready"] = True

            # Use PX4 simulation clock (sim_time) so velocity estimation, recording cadence,
            # and DAgger timers remain exact regardless of PX4_SIM_SPEED_FACTOR / CPU load.
            sim_t = float(int_state.get("sim_time", 0.0))
            if sim_t <= 0.0:
                sim_t = loop_start

            # 2. Read latest Target telemetry and estimate velocity via EMA filter
            latest_tgt = drain_latest_json(tgt_sock)
            if latest_tgt is not None:
                if prev_tgt is not None and prev_tgt_t is not None:
                    dt = sim_t - prev_tgt_t
                    if dt > 0.005:
                        alpha = 0.45
                        raw_vx = (latest_tgt["x"] - prev_tgt["x"]) / dt
                        raw_vy = (latest_tgt["y"] - prev_tgt["y"]) / dt
                        raw_vz = (latest_tgt["z"] - prev_tgt["z"]) / dt
                        tgt_vel["vx"] = alpha * raw_vx + (1.0 - alpha) * tgt_vel["vx"]
                        tgt_vel["vy"] = alpha * raw_vy + (1.0 - alpha) * tgt_vel["vy"]
                        tgt_vel["vz"] = alpha * raw_vz + (1.0 - alpha) * tgt_vel["vz"]

                prev_tgt = {"x": latest_tgt["x"], "y": latest_tgt["y"], "z": latest_tgt["z"]}
                prev_tgt_t = sim_t
                tgt_pos.update(prev_tgt)
                tgt_pos["ready"] = True

            if not (int_state["ready"] and tgt_pos["ready"]):
                time.sleep(0.05)
                continue

            # 3. Wait until Interceptor reaches start altitude -> send GO signal
            if not go_sent:
                if abs(int_state["z"] - (-cfg.target_alt)) < 1.0:
                    go_sock.sendto(b"GO", ("127.0.0.1", cfg.go_port))
                    go_sent = True
                    last_record_t = sim_t
                    next_perturb_t = sim_t + random.uniform(18.0, 30.0)
                    print(f"[ORACLE] Interceptor at {cfg.target_alt:.0f}m -> GO sent! Starting recording.")
                else:
                    time.sleep(0.05)
                    continue

            # 4. Compute expert Oracle command
            in_fov = oracle.check_in_fov(int_state, tgt_pos, sim_t)
            oracle_cmd = oracle.compute_command(int_state, tgt_pos, tgt_vel, in_fov)

            # 5. Optional DAgger perturbation (applied to exec_cmd while oracle_cmd stays the label).
            # Gentle 0.6 rad/s yaw for 0.6-0.9 s (~20-30 deg) pushes the target toward the edge
            # of the 60 deg FOV so the VLA learns sharp off-center recovery.
            exec_cmd = dict(oracle_cmd)
            if cfg.enable_perturb:
                if sim_t >= next_perturb_t and sim_t > perturb_end_t:
                    perturb_end_t = sim_t + random.uniform(0.6, 0.9)
                    perturb_dir = random.choice([-1.0, 1.0])
                    next_perturb_t = perturb_end_t + random.uniform(18.0, 30.0)

                if sim_t < perturb_end_t:
                    exec_cmd["vx"] = 0.0
                    exec_cmd["vy"] = 0.0
                    exec_cmd["yaw_rate"] = 0.6 * perturb_dir

            cmd_sock.sendto(json.dumps(exec_cmd).encode(), ("127.0.0.1", cfg.cmd_port))

            # 6. Record dataset at exact 5 Hz simulation time (non-blocking via DatasetWriter)
            frame = camera.get_frame()
            if frame is None:
                if (loop_start - last_cam_warn_t) >= 3.0:
                    last_cam_warn_t = loop_start
                    print(f"[ORACLE] WARNING: No camera frame received on TCP {cfg.cam_port}!")
            elif (sim_t - last_record_t) >= record_period:
                last_record_t = sim_t
                img_name = f"frame_{step:06d}.jpg"

                cur_vx_body, cur_vy_body = world_to_body_xy(
                    int_state["vx"], int_state["vy"], int_state["yaw"]
                )
                # Relative target bearing, elevation, and distance in camera frame
                # (used as auxiliary supervision signal during VLA training)
                dx_rec = tgt_pos["x"] - int_state["x"]
                dy_rec = tgt_pos["y"] - int_state["y"]
                dz_rec = tgt_pos["z"] - int_state["z"]
                dist_rec = math.hypot(dx_rec, dy_rec)
                rel_yaw_rec = wrap_angle(math.atan2(dy_rec, dx_rec) - int_state["yaw"])
                rel_elev_rec = math.atan2(-dz_rec, max(dist_rec, 1e-3)) - int_state["pitch"]

                record = {
                    "step": step,
                    "timestamp": round(time.time(), 3),
                    "image": img_name,
                    "in_fov": in_fov,
                    "target_rel": [
                        round(rel_yaw_rec, 4),
                        round(rel_elev_rec, 4),
                        round(dist_rec, 4),
                    ],
                    "state": [
                        round(cur_vx_body, 4),
                        round(cur_vy_body, 4),
                        round(int_state["vz"], 4),
                        round(int_state["roll"], 4),
                        round(int_state["pitch"], 4),
                        round(int_state["yaw_rate"], 4),
                    ],
                    "action": [
                        round(oracle_cmd["vx"], 4),
                        round(oracle_cmd["vy"], 4),
                        round(oracle_cmd["vz"], 4),
                        round(oracle_cmd["yaw_rate"], 4),
                    ],
                }
                writer.enqueue(img_name, frame, record)

                if step % 50 == 0:
                    dist = math.hypot(tgt_pos["x"] - int_state["x"], tgt_pos["y"] - int_state["y"])
                    alt = -int_state["z"]
                    print(
                        f"[ORACLE] Step {step:05d} | Dist={dist:4.1f}m | Alt={alt:4.1f}m | "
                        f"InFOV={str(in_fov):5s} | Cmd=({oracle_cmd['vx']:+.2f}, "
                        f"{oracle_cmd['vy']:+.2f}, {oracle_cmd['vz']:+.2f}, {oracle_cmd['yaw_rate']:+.2f})"
                    )

                step += 1
                if cfg.max_frames > 0 and step >= cfg.max_frames:
                    print(f"[ORACLE] Target reached: {step} frames recorded.")
                    break

            # 7. Maintain exact 20 Hz loop cadence
            elapsed = time.monotonic() - loop_start
            sleep_time = ctrl_period - elapsed
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print(f"\n[ORACLE] Stopped by user. Recorded frames: {step}")
    finally:
        camera.stop()
        writer.close()
        for s in (cmd_sock, go_sock, int_sock, tgt_sock):
            s.close()


if __name__ == "__main__":
    main()
