"""
Local closed-loop inference node for AeroFlowVLA (when a local GPU is available).
Uses the exact same model architecture (`AeroFlowVLA`), 2-frame temporal input,
and 6-D proprioception interface as `train_flow_vla.py` and `vla_server.py`.
"""

import collections
import json
import math
import os
import socket
import struct
import threading
import time

import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from model_vla import AeroFlowVLA, CHUNK_SIZE, build_proprio_vector, load_head_config

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
CKPT_DIR = os.getenv("CKPT_DIR", "checkpoints/flow_vla_v3")

PROMPT_TEXT = (
    "You are an autonomous interceptor drone. "
    "Given the previous and current camera frames, output the velocity control chunk "
    "to intercept the target drone, or rotate in place to search if the target is not visible."
)

TARGET_ALT = 8.0
MIN_ALT = 2.5
CTRL_HZ = 20.0
STEP_DT = 0.2
FRAME_DELTA_SEC = 0.4

CAM_HOST = os.getenv("CAM_HOST", "127.0.0.1")
CAM_PORT = int(os.getenv("CAM_PORT", "5558"))
CMD_PORT = 5555
INT_TELEM_PORT = 5556
GO_PORT = 5559


def world_to_body_xy(wx: float, wy: float, yaw: float) -> tuple[float, float]:
    cy, sy = math.cos(yaw), math.sin(yaw)
    return wx * cy + wy * sy, -wx * sy + wy * cy


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def load_vla(device: torch.device, dtype: torch.dtype):
    head_cfg = load_head_config(CKPT_DIR)
    print(
        f"[VLA] Loading AeroFlowVLA from '{CKPT_DIR}' on {device} ({dtype}) | "
        f"Head: {head_cfg['head_type']}..."
    )
    processor = AutoProcessor.from_pretrained(f"{CKPT_DIR}/processor")
    base_vlm = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    vlm = PeftModel.from_pretrained(base_vlm, f"{CKPT_DIR}/vlm_lora").merge_and_unload()

    cond_dim = base_vlm.config.text_config.hidden_size
    model = AeroFlowVLA(
        vlm=vlm,
        cond_dim=cond_dim,
        head_type=head_cfg["head_type"],
        expert_layers=head_cfg["expert_layers"],
    ).to(device)
    model.action_head.load_state_dict(
        torch.load(f"{CKPT_DIR}/action_head.pt", map_location=device, weights_only=True)
    )
    model.eval()
    print("[VLA] Model loaded and ready!")
    return processor, model


def camera_listener(frame_buffer: collections.deque, lock: threading.Lock, stop: threading.Event):
    while not stop.is_set():
        sock = None
        try:
            sock = socket.create_connection((CAM_HOST, CAM_PORT), timeout=5.0)
            print(f"[VLA] Connected to camera bridge on TCP {CAM_HOST}:{CAM_PORT}!")
            while not stop.is_set():
                header = recv_exact(sock, 12)
                if header is None:
                    break
                w, h, length = struct.unpack("<III", header)
                raw = recv_exact(sock, length)
                if raw is None:
                    break
                if length == w * h * 3:
                    rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
                    with lock:
                        frame_buffer.append((time.monotonic(), rgb))
        except Exception as e:
            if not stop.is_set():
                print(f"[VLA] Waiting for camera bridge ({e})...")
                time.sleep(1.0)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass


def pick_prev_rgb(frames: list, now: float) -> np.ndarray:
    target_t = now - FRAME_DELTA_SEC
    best_rgb = frames[0][1]
    best_err = abs(frames[0][0] - target_t)
    for ts, rgb in frames:
        err = abs(ts - target_t)
        if err < best_err:
            best_err = err
            best_rgb = rgb
    return best_rgb


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    processor, model = load_vla(device, dtype)

    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": PROMPT_TEXT},
            ],
        }
    ]
    prompt_str = processor.apply_chat_template(msgs, add_generation_prompt=False)

    frame_buffer = collections.deque(maxlen=60)
    cam_lock = threading.Lock()
    stop_event = threading.Event()
    threading.Thread(
        target=camera_listener, args=(frame_buffer, cam_lock, stop_event), daemon=True
    ).start()

    int_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    int_sock.bind(("0.0.0.0", INT_TELEM_PORT))
    int_sock.setblocking(False)
    cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    go_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    state_lock = threading.Lock()
    int_state = {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "vx": 0.0, "vy": 0.0, "vz": 0.0,
        "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "yaw_rate": 0.0,
        "ready": False,
    }

    chunk_lock = threading.Lock()
    shared = {"chunk": None, "start_t": 0.0}

    def inference_worker():
        while not stop_event.is_set():
            with cam_lock:
                frames = list(frame_buffer)
            with state_lock:
                st = dict(int_state)

            if len(frames) < 2 or not st["ready"]:
                time.sleep(0.05)
                continue

            now = time.monotonic()
            t0 = time.perf_counter()
            prev_img = Image.fromarray(pick_prev_rgb(frames, now))
            curr_img = Image.fromarray(frames[-1][1])

            vx_b, vy_b = world_to_body_xy(st["vx"], st["vy"], st["yaw"])
            proprio = build_proprio_vector(
                [vx_b, vy_b, st["vz"], st["roll"], st["pitch"], st["yaw_rate"]]
            )
            proprio_t = torch.tensor([proprio], dtype=torch.float32, device=device)

            inputs = processor(text=[prompt_str], images=[[prev_img, curr_img]], return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast(
                device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")
            ):
                actions = model.predict_actions(
                    input_ids=inputs["input_ids"].to(device),
                    attention_mask=inputs["attention_mask"].to(device),
                    pixel_values=inputs["pixel_values"].to(device, dtype=dtype),
                    pixel_attention_mask=(
                        inputs["pixel_attention_mask"].to(device)
                        if "pixel_attention_mask" in inputs
                        else None
                    ),
                    proprio_state=proprio_t,
                    num_steps=10,
                )[0].cpu().numpy()

            ms = (time.perf_counter() - t0) * 1000.0
            with chunk_lock:
                shared["chunk"] = actions
                shared["start_t"] = now

            a0 = actions[0]
            print(
                f"[VLA] {ms:4.0f}ms | Step0: vx={a0[0]:+.2f} vy={a0[1]:+.2f} "
                f"vz={a0[2]:+.2f} yr={a0[3]:+.2f}"
            )

    threading.Thread(target=inference_worker, daemon=True).start()

    go_sent = False
    try:
        while True:
            while True:
                try:
                    data, _ = int_sock.recvfrom(4096)
                    with state_lock:
                        int_state.update(json.loads(data.decode()))
                        int_state["ready"] = True
                except BlockingIOError:
                    break
                except Exception:
                    break

            with state_lock:
                ready = int_state["ready"]
                cur_z = int_state["z"]

            if not ready:
                time.sleep(0.05)
                continue

            if not go_sent:
                if abs(cur_z - (-TARGET_ALT)) < 1.0:
                    go_sock.sendto(b"GO", ("127.0.0.1", GO_PORT))
                    go_sent = True
                    print(f"[VLA] Target altitude ({TARGET_ALT:.0f}m) reached -> GO sent!")
                else:
                    time.sleep(0.05)
                    continue

            with chunk_lock:
                chunk = shared["chunk"]
                t_start = shared["start_t"]

            if chunk is not None:
                elapsed = time.monotonic() - t_start
                idx = min(CHUNK_SIZE - 1, max(0, int(elapsed / STEP_DT)))
                a = chunk[idx]
                vz = float(a[2])
                if cur_z > -MIN_ALT:
                    vz = min(vz, -1.2)
                cmd = {
                    "vx": round(float(a[0]), 3),
                    "vy": round(float(a[1]), 3),
                    "vz": round(vz, 3),
                    "yaw_rate": round(float(a[3]), 3),
                }
                cmd_sock.sendto(json.dumps(cmd).encode(), ("127.0.0.1", CMD_PORT))

            time.sleep(1.0 / CTRL_HZ)
    except KeyboardInterrupt:
        print("\n[VLA] Stopped.")
    finally:
        stop_event.set()
        for s in (int_sock, cmd_sock, go_sock):
            s.close()


if __name__ == "__main__":
    main()
