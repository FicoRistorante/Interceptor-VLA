"""
Thin client for remote closed-loop inference against `vla_server.py` (e.g. on Colab).

Responsibilities:
  1. Continuously reads raw RGB frames from `gz_cam_bridge` (TCP 5558) into a ring buffer.
  2. Receives Interceptor telemetry from `rust-flight-core` (UDP 5556).
  3. Waits until the Interceptor reaches start altitude (8 m), then sends `GO` to `target_drone.py`.
  4. Queries the remote VLA server asynchronously every `REPLAN_INTERVAL` seconds with
     (img_prev, img_curr, proprio_state) and receives an 8-step action chunk.
  5. Dispatches the latency-compensated chunk step at 20 Hz to `rust-flight-core` (UDP 5555)
     and renders a live trajectory HUD (`debug_hud.jpg`).
"""

import collections
import json
import math
import os
import socket
import struct
import sys
import threading
import time

import cv2
import numpy as np
import requests

# ==========================================
# CONFIGURATION
# ==========================================
_default_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
VLA_SERVER_URL = (
    os.getenv("VLA_SERVER_URL", _default_url).rstrip("/").removesuffix("/predict")
)
HUD_PATH = os.getenv("HUD_PATH", "/workspace/vla-training/debug_hud.jpg")

TARGET_ALT = 8.0
MIN_ALT = 2.5                # Hard floor limit (matches oracle.py)
CTRL_HZ = 20.0               # 20 Hz command dispatch to rust-flight-core
STEP_DT = 0.2                # 1 action chunk step = 0.2 s (5 Hz training cadence)
FRAME_DELTA_SEC = 0.4        # Gap between img_prev and img_curr (2 frames at 5 Hz)
REPLAN_INTERVAL = 0.1        # Re-query remote server as soon as previous request returns

# Velocity caps tuned for ~400-550 ms remote tunnel RTT (prevents overshooting the target
# between chunks while keeping full yaw responsiveness to center the target in the FOV)
MAX_CLIENT_VX = float(os.getenv("MAX_CLIENT_VX", "1.5"))
MAX_CLIENT_VY = float(os.getenv("MAX_CLIENT_VY", "1.5"))
YAW_GAIN = float(os.getenv("YAW_GAIN", "1.2"))

# Must match model_vla.py and oracle.py verbatim
PROPRIO_SCALES = [6.0, 6.0, 2.5, math.pi, math.pi, 2.5]

# Optional debugging flag: set PURE_VISION=1 to zero out proprioception
PURE_VISION = os.getenv("PURE_VISION", "0") == "1"

# Network ports
CMD_PORT = 5555                                # UDP Out: velocity commands -> rust-flight-core
INT_TELEM_PORT = 5556                          # UDP In:  Interceptor telemetry
CAM_HOST = os.getenv("CAM_HOST", "127.0.0.1")  # TCP In:  gz_cam_bridge
CAM_PORT = int(os.getenv("CAM_PORT", "5558"))
GO_PORT = 5559                                 # UDP Out: GO signal -> target_drone.py


def world_to_body_xy(wx: float, wy: float, yaw: float) -> tuple[float, float]:
    """Transforms NED world XY velocity into body frame (forward, right)."""
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return wx * cy + wy * sy, -wx * sy + wy * cy


def build_proprio_vector(proprio: list[float]) -> list[float]:
    """Normalizes the 6-D proprioception vector to [-1, 1] (matches model_vla.py)."""
    return [
        max(-1.0, min(1.0, float(p) / s))
        for p, s in zip(proprio, PROPRIO_SCALES)
    ]


def apply_floor_guard(current_z: float, vz_cmd: float) -> float:
    """Prevents descending below MIN_ALT in NED coordinates (+z = down)."""
    floor_z = -MIN_ALT
    if current_z > floor_z:
        return min(vz_cmd, -1.2)
    if current_z > (floor_z - 0.5) and vz_cmd > 0.0:
        return 0.0
    return vz_cmd


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def camera_reader_thread(
    frame_buffer: collections.deque,
    cam_lock: threading.Lock,
    sim_time_ref: list[float],
    stop_event: threading.Event,
) -> None:
    """Reads raw RGB frames from gz_cam_bridge (TCP 5558) and buffers JPEG-encoded frames."""
    while not stop_event.is_set():
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5.0)
            sock.connect((CAM_HOST, CAM_PORT))
            print(f"[CLIENT] Connected to camera bridge on TCP {CAM_HOST}:{CAM_PORT}!")

            while not stop_event.is_set():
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

                ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    ts = sim_time_ref[0] if sim_time_ref[0] > 0.0 else time.monotonic()
                    with cam_lock:
                        frame_buffer.append((ts, enc.tobytes()))
        except Exception as e:
            if not stop_event.is_set():
                print(f"[CLIENT] Waiting for camera bridge on TCP {CAM_PORT} ({e})...")
                time.sleep(1.0)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass


def pick_prev_frame(frames_snapshot: list, now: float) -> bytes:
    """Selects the buffered frame closest to (now - FRAME_DELTA_SEC)."""
    target_t = now - FRAME_DELTA_SEC
    best_jpg = frames_snapshot[0][1]
    best_err = abs(frames_snapshot[0][0] - target_t)
    for ts, jpg in frames_snapshot:
        err = abs(ts - target_t)
        if err < best_err:
            best_err = err
            best_jpg = jpg
    return best_jpg


def draw_hud(
    frame_jpg: bytes,
    chunk: list,
    cmd: dict,
    chunk_idx: int,
    rtt_ms: float,
    gpu_ms: float,
    alt: float,
    aux: dict | None = None,
) -> None:
    """Projects the predicted 8-step action chunk onto the camera image and saves debug_hud.jpg."""
    arr = np.frombuffer(frame_jpg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return

    h, w = img.shape[:2]
    cx, cy = int(w / 2), int(h / 2)
    focal = w * 0.86  # ~60 deg HFOV (x500_mono_cam: f = (w/2) / tan(30 deg))

    # 1. Center crosshair
    cv2.line(img, (cx - 10, cy), (cx + 10, cy), (255, 255, 255), 1)
    cv2.line(img, (cx, cy - 10), (cx, cy + 10), (255, 255, 255), 1)

    # 2. Integrate action chunk in body frame and project into image coordinates
    x, y, z, yaw = 0.0, 0.0, 0.0, 0.0
    pts_2d = [(cx, h - 10)]
    for step in chunk:
        vx, vy, vz, yr = float(step[0]), float(step[1]), float(step[2]), float(step[3])
        c, s = math.cos(yaw), math.sin(yaw)
        x += (vx * c - vy * s) * STEP_DT
        y += (vx * s + vy * c) * STEP_DT
        z += vz * STEP_DT
        yaw += yr * STEP_DT

        if x > 0.3:
            u = int(cx + (y / x) * focal)
            v = int(cy + (z / x) * focal)
            pts_2d.append((u, v))

    if len(pts_2d) > 1:
        for i in range(len(pts_2d) - 1):
            cv2.line(img, pts_2d[i], pts_2d[i + 1], (100, 255, 0), 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts_2d[1:]):
            color = (0, 220, 255) if idx == chunk_idx else (100, 255, 0)
            radius = 5 if idx == chunk_idx else 3
            cv2.circle(img, pt, radius, color, -1, cv2.LINE_AA)

    # 3. Top yaw-rate bar (left = negative, right = positive)
    bar_len = max(-100, min(100, int(cmd["yaw_rate"] * 50)))
    cv2.rectangle(img, (cx - 100, 12), (cx + 100, 22), (180, 180, 180), 1)
    if bar_len >= 0:
        cv2.rectangle(img, (cx, 12), (cx + bar_len, 22), (255, 180, 0), -1)
    else:
        cv2.rectangle(img, (cx + bar_len, 12), (cx, 22), (0, 100, 255), -1)

    # 3b. Auxiliary target-localization reticle (red circle where VLA believes target is)
    if aux is not None and aux.get("in_fov_prob", 0.0) >= 0.5:
        tx = int(cx + max(-1.0, min(1.0, aux.get("rel_yaw_norm", 0.0))) * (w / 2.0))
        ty = int(cy - max(-1.0, min(1.0, aux.get("rel_elev_norm", 0.0))) * (h / 2.0))
        cv2.circle(img, (tx, ty), 14, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(img, (tx - 6, ty), (tx + 6, ty), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.line(img, (tx, ty - 6), (tx, ty + 6), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"TGT {aux.get('dist_est', 0.0):.1f}m ({int(aux['in_fov_prob'] * 100)}%)",
            (max(4, tx - 35), max(36, ty - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    # 4. Bottom telemetry bar
    info = (
        f"ALT:{alt:4.1f}m | S:{chunk_idx}/7 | "
        f"VX:{cmd['vx']:+.1f} VY:{cmd['vy']:+.1f} VZ:{cmd['vz']:+.1f} YR:{cmd['yaw_rate']:+.2f} | "
        f"RTT:{rtt_ms:.0f}ms (GPU:{gpu_ms:.0f}ms)"
    )
    cv2.rectangle(img, (0, h - 24), (w, h), (0, 0, 0), -1)
    cv2.putText(img, info, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    # Atomic replace prevents image viewers from reading half-written JPEGs
    tmp_path = HUD_PATH + ".tmp.jpg"
    cv2.imwrite(tmp_path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    os.replace(tmp_path, HUD_PATH)


def main() -> None:
    print(f"[CLIENT] Starting VLA Remote Client -> {VLA_SERVER_URL}/predict (PURE_VISION={PURE_VISION})")

    frame_buffer = collections.deque(maxlen=120)
    cam_lock = threading.Lock()
    sim_time_ref = [0.0]  # Shared latest PX4 simulation timestamp (seconds)
    stop_event = threading.Event()
    threading.Thread(
        target=camera_reader_thread,
        args=(frame_buffer, cam_lock, sim_time_ref, stop_event),
        daemon=True,
    ).start()

    cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    go_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    int_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    int_sock.bind(("0.0.0.0", INT_TELEM_PORT))
    int_sock.setblocking(False)

    int_state = {
        "sim_time": 0.0,
        "x": 0.0, "y": 0.0, "z": 0.0,
        "vx": 0.0, "vy": 0.0, "vz": 0.0,
        "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "yaw_rate": 0.0,
        "ready": False,
    }

    smooth_cmd = [0.0, 0.0, 0.0, 0.0]

    lock = threading.Lock()
    shared = {
        "chunk": [[0.0, 0.0, 0.0, 0.0]] * 8,
        "aux": None,
        "chunk_start_t": time.monotonic(),
        "rtt_ms": 0.0,
        "gpu_ms": 0.0,
        "in_flight": False,
        "has_chunk": False,
    }

    session = requests.Session()

    def request_chunk(prev_jpg: bytes, curr_jpg: bytes, proprio_vec: list[float], t_capture: float):
        t0 = time.perf_counter()
        try:
            resp = session.post(
                f"{VLA_SERVER_URL}/predict",
                files={
                    "img_prev": ("prev.jpg", prev_jpg, "image/jpeg"),
                    "img_curr": ("curr.jpg", curr_jpg, "image/jpeg"),
                },
                data={"proprio_state": json.dumps(proprio_vec)},
                timeout=3.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            rtt_ms = (time.perf_counter() - t0) * 1000.0

            with lock:
                shared["chunk"] = payload["actions"]
                shared["aux"] = payload.get("aux")
                shared["chunk_start_t"] = t_capture
                shared["rtt_ms"] = rtt_ms
                shared["gpu_ms"] = float(payload.get("inference_ms", 0.0))
                shared["has_chunk"] = True
                a0 = payload["actions"][0]
                aux_p = payload.get("aux")
                aux_str = (
                    f" | AUX: yaw={aux_p['rel_yaw_norm']:+.2f} d={aux_p['dist_est']:.1f}m p={aux_p['in_fov_prob']:.2f}"
                    if aux_p
                    else ""
                )
                print(
                    f"[CLIENT] Chunk OK | RTT:{rtt_ms:4.0f}ms GPU:{shared['gpu_ms']:3.0f}ms | "
                    f"Step0: vx={a0[0]:+.2f} vy={a0[1]:+.2f} vz={a0[2]:+.2f} yr={a0[3]:+.2f}{aux_str}"
                )
        except Exception as e:
            print(f"[CLIENT] Inference error: {e}")
        finally:
            with lock:
                shared["in_flight"] = False

    go_sent = False
    at_alt_since: float | None = None
    last_req_t = 0.0
    last_hud_t = 0.0
    last_seen_dir = 1.0
    fov_lost_since: float | None = None

    print(f"[CLIENT] Waiting for telemetry (UDP {INT_TELEM_PORT}) and camera (TCP {CAM_PORT})...")

    try:
        while True:
            now = time.monotonic()

            # 1. Drain latest Interceptor telemetry
            while True:
                try:
                    data, _ = int_sock.recvfrom(4096)
                    int_state.update(json.loads(data.decode()))
                    int_state["ready"] = True
                except BlockingIOError:
                    break
                except Exception:
                    break

            sim_t = float(int_state.get("sim_time", 0.0))
            if sim_t <= 0.0:
                sim_t = now
            sim_time_ref[0] = sim_t

            with cam_lock:
                frames_snapshot = list(frame_buffer)

            if not int_state["ready"] or len(frames_snapshot) < 2:
                time.sleep(0.05)
                continue

            # 2. Wait until Interceptor is stably at 8 m for 1.0 s (clean level frames in buffer)
            if at_alt_since is None:
                if abs(int_state["z"] - (-TARGET_ALT)) < 0.8:
                    at_alt_since = now
                    print(f"[CLIENT] Interceptor at {TARGET_ALT:.0f}m -> warming up VLA before sending GO...")
                else:
                    time.sleep(0.05)
                    continue

            if (now - at_alt_since) < 1.0:
                vz_hold = max(-1.5, min(1.5, 1.2 * (-TARGET_ALT - int_state["z"])))
                cmd_sock.sendto(
                    json.dumps({"vx": 0.0, "vy": 0.0, "vz": vz_hold, "yaw_rate": 0.0}).encode(),
                    ("127.0.0.1", CMD_PORT),
                )
                time.sleep(1.0 / CTRL_HZ)
                continue

            # 3. Request new action chunk asynchronously (runs already during warm-up!)
            with lock:
                is_busy = shared["in_flight"]

            if not is_busy and (now - last_req_t) >= REPLAN_INTERVAL:
                last_req_t = now
                curr_jpg = frames_snapshot[-1][1]
                prev_jpg = pick_prev_frame(frames_snapshot, sim_t)

                if PURE_VISION:
                    proprio_vec = [0.0] * 6
                else:
                    cur_vx_body, cur_vy_body = world_to_body_xy(
                        int_state["vx"], int_state["vy"], int_state["yaw"]
                    )
                    proprio_vec = build_proprio_vector([
                        cur_vx_body,
                        cur_vy_body,
                        int_state["vz"],
                        int_state["roll"],
                        int_state["pitch"],
                        int_state["yaw_rate"],
                    ])

                with lock:
                    shared["in_flight"] = True

                threading.Thread(
                    target=request_chunk,
                    args=(prev_jpg, curr_jpg, proprio_vec, sim_t),
                    daemon=True,
                ).start()

            # 4. Execute latency-compensated chunk step in simulation time (RTF-invariant)
            with lock:
                chunk = shared["chunk"]
                aux = shared["aux"]
                elapsed = sim_t - shared["chunk_start_t"]
                rtt_ms = shared["rtt_ms"]
                gpu_ms = shared["gpu_ms"]
                has_chunk = shared["has_chunk"]

            if not has_chunk:
                vz_hold = max(-1.5, min(1.5, 1.2 * (-TARGET_ALT - int_state["z"])))
                cmd = {"vx": 0.0, "vy": 0.0, "vz": vz_hold, "yaw_rate": 0.0}
                chunk_idx = 0
            else:
                # Send GO only AFTER the first VLA chunk arrived (target stays centered during warmup)
                if not go_sent:
                    go_sock.sendto(b"GO", ("127.0.0.1", GO_PORT))
                    go_sent = True
                    print("[CLIENT] First VLA chunk ready -> GO sent to target! Engaging pursuit.")

                chunk_idx = min(len(chunk) - 1, max(0, int(elapsed / STEP_DT)))
                act = chunk[chunk_idx]

                vx, vy, vz, yr = float(act[0]), float(act[1]), float(act[2]), float(act[3])
                vx = max(-MAX_CLIENT_VX, min(MAX_CLIENT_VX, vx))
                vy = max(-MAX_CLIENT_VY, min(MAX_CLIENT_VY, vy))
                yr = max(-2.5, min(2.5, yr * YAW_GAIN))

                # Aux-gated search fallback: if the VLA's own localization head reports
                # target lost (in_fov_prob < 0.25 for > 0.8 s), hover & scan slowly toward last seen side.
                if aux is not None:
                    prob = float(aux.get("in_fov_prob", 1.0))
                    if prob >= 0.4:
                        fov_lost_since = None
                        rel_yaw_n = float(aux.get("rel_yaw_norm", 0.0))
                        if abs(rel_yaw_n) > 0.1:
                            last_seen_dir = 1.0 if rel_yaw_n > 0.0 else -1.0
                    elif prob < 0.25:
                        if fov_lost_since is None:
                            fov_lost_since = now
                        if (now - fov_lost_since) >= 0.8:
                            vx, vy = 0.0, 0.0
                            vz = max(-1.5, min(1.5, 1.2 * (-TARGET_ALT - int_state["z"])))
                            yr = last_seen_dir * 0.8

                vz = apply_floor_guard(int_state["z"], vz)

                # Light EMA smoothing across chunk transitions
                alpha = 0.35
                smooth_cmd[0] = alpha * vx + (1.0 - alpha) * smooth_cmd[0]
                smooth_cmd[1] = alpha * vy + (1.0 - alpha) * smooth_cmd[1]
                smooth_cmd[2] = alpha * vz + (1.0 - alpha) * smooth_cmd[2]
                smooth_cmd[3] = alpha * yr + (1.0 - alpha) * smooth_cmd[3]

                cmd = {
                    "vx": smooth_cmd[0],
                    "vy": smooth_cmd[1],
                    "vz": smooth_cmd[2],
                    "yaw_rate": smooth_cmd[3],
                }

            cmd_sock.sendto(json.dumps(cmd).encode(), ("127.0.0.1", CMD_PORT))

            # 5. Update live HUD at ~5 Hz
            if (now - last_hud_t) >= 0.2:
                last_hud_t = now
                draw_hud(
                    frame_jpg=frames_snapshot[-1][1],
                    cmd=cmd,
                    chunk_idx=chunk_idx,
                    chunk=chunk,
                    rtt_ms=rtt_ms,
                    gpu_ms=gpu_ms,
                    alt=-int_state["z"],
                    aux=aux,
                )

            time.sleep(1.0 / CTRL_HZ)

    except KeyboardInterrupt:
        print("\n[CLIENT] Stopped.")
    finally:
        stop_event.set()
        for s in (cmd_sock, go_sock, int_sock):
            s.close()


if __name__ == "__main__":
    main()
