"""
FastAPI GPU inference server for AeroFlowVLA (e.g. running on Google Colab).
Exposes a `/predict` endpoint and optionally opens a Cloudflare Quick Tunnel
so the local `vla_remote_client.py` can fly the simulation in closed loop.
"""

import io
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from model_vla import AeroFlowVLA, load_head_config

# ==========================================
# CONFIGURATION
# ==========================================
CKPT_DIR = os.getenv("CKPT_DIR", "checkpoints/flow_vla_v3")
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
ENABLE_TUNNEL = os.getenv("ENABLE_TUNNEL", "1") == "1"

# Must match train_flow_vla.py verbatim
PROMPT_TEXT = (
    "You are an autonomous interceptor drone. "
    "Given the previous and current camera frames, output the velocity control chunk "
    "to intercept the target drone, or rotate in place to search if the target is not visible."
)


def get_free_port(start: int = 8000) -> int:
    """Finds an available local TCP port starting at `start` (useful on Colab restarts)."""
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free TCP port found")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    torch.bfloat16
    if (device.type == "cuda" and torch.cuda.is_bf16_supported())
    else torch.float16
)

head_cfg = load_head_config(CKPT_DIR)
print(
    f"[SERVER] Loading {CKPT_DIR} on {device} ({dtype}) | "
    f"Head: {head_cfg['head_type']} ({head_cfg['expert_layers']}L)...",
    flush=True,
)
processor = AutoProcessor.from_pretrained(f"{CKPT_DIR}/processor")
base_vlm = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
# Merge LoRA adapters into the base VLM for lower inference latency
vlm = PeftModel.from_pretrained(base_vlm, f"{CKPT_DIR}/vlm_lora").merge_and_unload()

cond_dim = base_vlm.config.text_config.hidden_size
model = AeroFlowVLA(
    vlm=vlm,
    cond_dim=cond_dim,
    head_type=head_cfg["head_type"],
    expert_layers=head_cfg["expert_layers"],
).to(device)
# Loads both AttentionPool (token_pool) and the OT-CFM FlowActionHead
model.action_head.load_state_dict(
    torch.load(f"{CKPT_DIR}/action_head.pt", map_location=device, weights_only=True)
)
model.eval()
print(
    f"[SERVER] Model ready! ImageSplitting={getattr(processor.image_processor, 'do_image_splitting', None)}",
    flush=True,
)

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
prompt_text = processor.apply_chat_template(msgs, add_generation_prompt=False)

app = FastAPI(title="AeroFlowVLA Inference Server")


@app.post("/predict")
async def predict(
    img_prev: UploadFile = File(...),
    img_curr: UploadFile = File(...),
    proprio_state: str = Form(...),
):
    """
    Expects:
      - img_prev: JPEG of previous camera frame (t - 0.4 s)
      - img_curr: JPEG of current camera frame (t)
      - proprio_state: JSON list of 6 normalized proprioception values
    Returns:
      - actions: 8x4 list [[vx, vy, vz, yaw_rate], ...] in physical units
      - inference_ms: GPU inference latency in milliseconds
    """
    t0 = time.perf_counter()
    prev_img = Image.open(io.BytesIO(await img_prev.read())).convert("RGB")
    curr_img = Image.open(io.BytesIO(await img_curr.read())).convert("RGB")
    state_tensor = torch.tensor([json.loads(proprio_state)], dtype=torch.float32, device=device)

    inputs = processor(text=[prompt_text], images=[[prev_img, curr_img]], return_tensors="pt")

    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")
    ):
        actions_t, aux_dict = model.predict_actions_with_aux(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
            pixel_values=inputs["pixel_values"].to(device, dtype=dtype),
            pixel_attention_mask=(
                inputs["pixel_attention_mask"].to(device)
                if "pixel_attention_mask" in inputs
                else None
            ),
            proprio_state=state_tensor,
            num_steps=10,
        )
        actions = actions_t[0].cpu().tolist()

    return {
        "actions": actions,
        "aux": aux_dict,
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


if __name__ == "__main__":
    # Clean up any leftover tunnel processes (helpful on Colab re-runs)
    subprocess.run("pkill -f cloudflared || true", shell=True)
    port = get_free_port(8000)

    if ENABLE_TUNNEL:
        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
        server = uvicorn.Server(config)
        threading.Thread(target=server.run, daemon=True).start()
        time.sleep(2)

        cf_bin = shutil.which("cloudflared") or "./cloudflared"
        proc = subprocess.Popen(
            [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}"],
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for line in proc.stderr:
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if match:
                    print(
                        f"\n>>> COLAB SERVER READY (Port {port}): {match.group(0)}/predict <<<\n",
                        flush=True,
                    )
                    break
            proc.wait()
        except KeyboardInterrupt:
            print("\n[SERVER] Stopped.", flush=True)
        finally:
            server.should_exit = True
            proc.terminate()
    else:
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
