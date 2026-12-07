"""
Automated offline evaluation & mirror-symmetry sanity check for AeroFlowVLA.

Supports two backends:
  1. Local (GPU or CPU):    --ckpt checkpoints/flow_vla_v3
  2. Remote (Colab server): --server-url https://<url>.trycloudflare.com

Evaluates the model across the validation split (`--split val`) or the entire
dataset (`--split all`) and reports:
  - Per-axis MAE & RMSE [vx, vy, vz, yaw_rate] (vision-only and full-state)
  - Breakdown by target visibility (`in_fov=True` vs. `in_fov=False`)
  - Directional sign accuracy for `yaw_rate` and `vy`
  - Horizontal mirror-symmetry check (visual collapse detector)
  - Optional JSON report (`--save-report`) and side-by-side HUD overlays (`--save-vis`)

Examples:
  # Local evaluation over full dataset + JSON report & comparison images:
  python3 eval_sanity.py --ckpt checkpoints/flow_vla_v3 --dataset ../data-gen/episode_002 \\
      --split all --save-report ../eval/report.json --save-vis ../eval/vis

  # Remote evaluation against a running Colab server:
  python3 eval_sanity.py --server-url https://xyz.trycloudflare.com \\
      --dataset ../data-gen/episode_002 --split val --max-samples 100
"""

import argparse
import io
import json
import math
import os
import time

import cv2
import numpy as np
import requests
from PIL import Image

from model_vla import PROPRIO_DIM, build_proprio_vector

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
FRAME_DELTA = 2
CHUNK_SIZE = 8
SKIP_START_STEPS = 20
VAL_SPLIT = 0.15
STEP_DT = 0.2

PROMPT_TEXT = (
    "You are an autonomous interceptor drone. "
    "Given the previous and current camera frames, output the velocity control chunk "
    "to intercept the target drone, or rotate in place to search if the target is not visible."
)


def load_valid_indices(dataset_dir: str) -> tuple[list[dict], list[int]]:
    meta_path = os.path.join(dataset_dir, "metadata.jsonl")
    with open(meta_path, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]

    start_idx = max(FRAME_DELTA, SKIP_START_STEPS)
    end_idx = len(records) - CHUNK_SIZE
    valid_indices = [
        i
        for i in range(start_idx, end_idx)
        if records[i + CHUNK_SIZE - 1]["step"] - records[i - FRAME_DELTA]["step"]
        == (CHUNK_SIZE - 1 + FRAME_DELTA)
    ]
    return records, valid_indices


# ==========================================
# INFERENCE BACKENDS (LOCAL OR REMOTE)
# ==========================================
class LocalPredictor:
    def __init__(self, ckpt_dir: str):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from model_vla import AeroFlowVLA, load_head_config

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        head_cfg = load_head_config(ckpt_dir)
        print(
            f"[EVAL] Loading local checkpoint '{ckpt_dir}' on {self.device} ({self.dtype}) | "
            f"Head: {head_cfg['head_type']}..."
        )
        self.processor = AutoProcessor.from_pretrained(os.path.join(ckpt_dir, "processor"))
        base_vlm = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, torch_dtype=self.dtype
        ).to(self.device)
        vlm = PeftModel.from_pretrained(
            base_vlm, os.path.join(ckpt_dir, "vlm_lora")
        ).merge_and_unload()

        cond_dim = base_vlm.config.text_config.hidden_size
        self.model = AeroFlowVLA(
            vlm=vlm,
            cond_dim=cond_dim,
            head_type=head_cfg["head_type"],
            expert_layers=head_cfg["expert_layers"],
        ).to(self.device)
        self.model.action_head.load_state_dict(
            torch.load(
                os.path.join(ckpt_dir, "action_head.pt"),
                map_location=self.device,
                weights_only=True,
            )
        )
        self.model.eval()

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
        self.prompt_str = self.processor.apply_chat_template(msgs, add_generation_prompt=False)

    def predict(
        self, img_prev: Image.Image, img_curr: Image.Image, proprio_vec: list[float]
    ) -> np.ndarray:
        torch = self.torch
        inputs = self.processor(
            text=[self.prompt_str], images=[[img_prev, img_curr]], return_tensors="pt"
        )
        proprio_t = torch.tensor([proprio_vec], dtype=torch.float32, device=self.device)

        with torch.no_grad(), torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=(self.device.type == "cuda"),
        ):
            actions = self.model.predict_actions(
                input_ids=inputs["input_ids"].to(self.device),
                attention_mask=inputs["attention_mask"].to(self.device),
                pixel_values=inputs["pixel_values"].to(self.device, dtype=self.dtype),
                pixel_attention_mask=(
                    inputs["pixel_attention_mask"].to(self.device)
                    if "pixel_attention_mask" in inputs
                    else None
                ),
                proprio_state=proprio_t,
                num_steps=10,
            )[0]
        return actions.cpu().numpy()  # [CHUNK_SIZE, 4]


class RemotePredictor:
    def __init__(self, server_url: str):
        self.url = server_url.rstrip("/").removesuffix("/predict") + "/predict"
        self.session = requests.Session()
        print(f"[EVAL] Using remote server: {self.url}")

    @staticmethod
    def _to_jpeg(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    def predict(
        self, img_prev: Image.Image, img_curr: Image.Image, proprio_vec: list[float]
    ) -> np.ndarray:
        resp = self.session.post(
            self.url,
            files={
                "img_prev": ("prev.jpg", self._to_jpeg(img_prev), "image/jpeg"),
                "img_curr": ("curr.jpg", self._to_jpeg(img_curr), "image/jpeg"),
            },
            data={"proprio_state": json.dumps(proprio_vec)},
            timeout=10.0,
        )
        resp.raise_for_status()
        return np.array(resp.json()["actions"], dtype=np.float32)


# ==========================================
# TRAJECTORY OVERLAY VISUALIZATION
# ==========================================
def project_chunk(chunk: np.ndarray, w: int, h: int) -> list[tuple[int, int]]:
    cx, cy = int(w / 2), int(h / 2)
    focal = w * 0.86  # ~60 deg HFOV
    x, y, z, yaw = 0.0, 0.0, 0.0, 0.0
    pts = [(cx, h - 10)]
    for step in chunk:
        vx, vy, vz, yr = float(step[0]), float(step[1]), float(step[2]), float(step[3])
        c, s = math.cos(yaw), math.sin(yaw)
        x += (vx * c - vy * s) * STEP_DT
        y += (vx * s + vy * c) * STEP_DT
        z += vz * STEP_DT
        yaw += yr * STEP_DT
        if x > 0.3:
            pts.append((int(cx + (y / x) * focal), int(cy + (z / x) * focal)))
    return pts


def save_comparison_image(
    img_curr: Image.Image,
    gt_chunk: np.ndarray,
    pred_chunk: np.ndarray,
    step_id: int,
    out_path: str,
) -> None:
    bgr = cv2.cvtColor(np.array(img_curr), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    cx, cy = int(w / 2), int(h / 2)

    cv2.line(bgr, (cx - 10, cy), (cx + 10, cy), (255, 255, 255), 1)
    cv2.line(bgr, (cx, cy - 10), (cx, cy + 10), (255, 255, 255), 1)

    # Green = Oracle ground truth, Cyan = VLA prediction
    for pts, color in [
        (project_chunk(gt_chunk, w, h), (0, 220, 0)),
        (project_chunk(pred_chunk, w, h), (255, 220, 0)),
    ]:
        for i in range(len(pts) - 1):
            cv2.line(bgr, pts[i], pts[i + 1], color, 2, cv2.LINE_AA)
        for pt in pts[1:]:
            cv2.circle(bgr, pt, 3, color, -1, cv2.LINE_AA)

    gt0, pr0 = gt_chunk[0], pred_chunk[0]
    cv2.rectangle(bgr, (0, h - 38), (w, h), (0, 0, 0), -1)
    cv2.putText(
        bgr,
        f"Step {step_id} | GT(green): vx={gt0[0]:+.1f} vy={gt0[1]:+.1f} yr={gt0[3]:+.2f}",
        (6, h - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (0, 230, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        bgr,
        f"VLA(cyan):  vx={pr0[0]:+.1f} vy={pr0[1]:+.1f} yr={pr0[3]:+.2f}",
        (6, h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 220, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(out_path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ==========================================
# MAIN
# ==========================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated offline evaluation & mirror-symmetry check for AeroFlowVLA"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", help="Path to local checkpoint directory (e.g. checkpoints/flow_vla_v3)")
    group.add_argument("--server-url", help="URL of running remote server (e.g. https://xxx.trycloudflare.com)")

    parser.add_argument("--dataset", default="../data-gen/episode_002", help="Path to dataset directory")
    parser.add_argument("--split", choices=["val", "all"], default="val", help="Evaluate val split or full dataset")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every N-th sample (1 = all)")
    parser.add_argument("--max-samples", type=int, default=0, help="Maximum samples to evaluate (0 = unlimited)")
    parser.add_argument("--mirror-samples", type=int, default=40, help="Number of samples for mirror-symmetry check")
    parser.add_argument("--save-report", default="", help="Optional JSON report path (e.g. ../eval/report.json)")
    parser.add_argument("--save-vis", default="", help="Optional directory for Oracle-vs-VLA comparison images")
    parser.add_argument("--vis-count", type=int, default=12, help="Number of comparison images to save")
    args = parser.parse_args()

    predictor = LocalPredictor(args.ckpt) if args.ckpt else RemotePredictor(args.server_url)

    records, valid_indices = load_valid_indices(args.dataset)
    if args.split == "val":
        val_start = int(len(valid_indices) * (1.0 - VAL_SPLIT))
        eval_indices = valid_indices[val_start:]
    else:
        eval_indices = valid_indices

    eval_indices = eval_indices[:: max(1, args.stride)]
    if args.max_samples > 0:
        eval_indices = eval_indices[: args.max_samples]

    if not eval_indices:
        raise RuntimeError("No valid evaluation frames found in dataset.")

    if args.save_vis:
        os.makedirs(args.save_vis, exist_ok=True)
        # Prefer frames where the Oracle moves forward (vx > 0.5) so the green GT path is clearly visible
        fwd_positions = [
            pos for pos, idx in enumerate(eval_indices) if records[idx]["action"][0] > 0.5
        ]
        pool = fwd_positions if len(fwd_positions) >= args.vis_count else list(range(len(eval_indices)))
        vis_step = max(1, len(pool) // max(1, args.vis_count))
        vis_positions = set(pool[::vis_step][: args.vis_count])
    else:
        vis_positions = set()
    mirror_stride = max(1, len(eval_indices) // max(1, args.mirror_samples))

    img_dir = os.path.join(args.dataset, "images")
    zeros_proprio = [0.0] * PROPRIO_DIM

    errs_full, errs_vis = [], []
    errs_in_fov, errs_out_fov = [], []
    yaw_matches, yaw_total = 0, 0
    vy_matches, vy_total = 0, 0
    mirror_flips, mirror_total = 0, 0
    pred_yaw_mean_acc = []

    t_start = time.perf_counter()
    print(f"[EVAL] Evaluating {len(eval_indices)} samples (split={args.split})...")

    for k, idx in enumerate(eval_indices):
        rec_prev = records[idx - FRAME_DELTA]
        rec_curr = records[idx]
        gt_chunk = np.array([records[idx + j]["action"] for j in range(CHUNK_SIZE)], dtype=np.float32)
        gt0 = gt_chunk[0]
        proprio_vec = build_proprio_vector(rec_curr["state"])

        img_prev = Image.open(os.path.join(img_dir, rec_prev["image"])).convert("RGB")
        img_curr = Image.open(os.path.join(img_dir, rec_curr["image"])).convert("RGB")

        # 1. Vision-only prediction (proprio = 0)
        pred_vis_chunk = predictor.predict(img_prev, img_curr, zeros_proprio)
        pred_vis0 = pred_vis_chunk[0]
        err_vis = pred_vis0 - gt0
        errs_vis.append(err_vis)
        pred_yaw_mean_acc.append(float(pred_vis0[3]))

        if rec_curr.get("in_fov", True):
            errs_in_fov.append(err_vis)
        else:
            errs_out_fov.append(err_vis)

        # 2. Full-state prediction (with ground-truth proprioception)
        pred_full_chunk = predictor.predict(img_prev, img_curr, proprio_vec)
        errs_full.append(pred_full_chunk[0] - gt0)

        # 3. Directional sign accuracy (vision-only)
        if abs(gt0[3]) > 0.25:
            yaw_total += 1
            if np.sign(pred_vis0[3]) == np.sign(gt0[3]):
                yaw_matches += 1
        if abs(gt0[1]) > 0.50:
            vy_total += 1
            if np.sign(pred_vis0[1]) == np.sign(gt0[1]):
                vy_matches += 1

        # 4. Horizontal mirror-symmetry check (visual collapse detector)
        if k % mirror_stride == 0 and abs(pred_vis0[3]) > 0.15:
            mirror_total += 1
            pred_flip0 = predictor.predict(
                img_prev.transpose(Image.FLIP_LEFT_RIGHT),
                img_curr.transpose(Image.FLIP_LEFT_RIGHT),
                zeros_proprio,
            )[0]
            if np.sign(pred_flip0[3]) == -np.sign(pred_vis0[3]):
                mirror_flips += 1

        # 5. Optional Oracle-vs-VLA comparison overlay (selected from forward-moving frames)
        if k in vis_positions:
            out_img = os.path.join(args.save_vis, f"eval_step_{rec_curr['step']:06d}.jpg")
            save_comparison_image(img_curr, gt_chunk, pred_vis_chunk, rec_curr["step"], out_img)

        if (k + 1) % 25 == 0 or (k + 1) == len(eval_indices):
            elapsed = time.perf_counter() - t_start
            print(f"[EVAL] Progress: {k + 1}/{len(eval_indices)} ({elapsed:.1f} s)")

    errs_vis_arr = np.array(errs_vis)
    errs_full_arr = np.array(errs_full)
    mae_vis = np.mean(np.abs(errs_vis_arr), axis=0)
    rmse_vis = np.sqrt(np.mean(errs_vis_arr ** 2, axis=0))
    mae_full = np.mean(np.abs(errs_full_arr), axis=0)

    sym_pct = (100.0 * mirror_flips / mirror_total) if mirror_total > 0 else None
    yaw_acc = (100.0 * yaw_matches / yaw_total) if yaw_total > 0 else None
    vy_acc = (100.0 * vy_matches / vy_total) if vy_total > 0 else None
    mean_pred_yaw = float(np.mean(pred_yaw_mean_acc))

    print("\n==================== EVALUATION SUMMARY ====================")
    print(f"Samples evaluated     : {len(eval_indices)} (split={args.split})")
    print(f"MAE  Vision-Only      : vx={mae_vis[0]:.3f}  vy={mae_vis[1]:.3f}  vz={mae_vis[2]:.3f}  yr={mae_vis[3]:.3f}")
    print(f"RMSE Vision-Only      : vx={rmse_vis[0]:.3f}  vy={rmse_vis[1]:.3f}  vz={rmse_vis[2]:.3f}  yr={rmse_vis[3]:.3f}")
    print(f"MAE  Full-State       : vx={mae_full[0]:.3f}  vy={mae_full[1]:.3f}  vz={mae_full[2]:.3f}  yr={mae_full[3]:.3f}")
    if errs_in_fov:
        m_in = np.mean(np.abs(errs_in_fov), axis=0)
        print(f"MAE  In-FOV  ({len(errs_in_fov):4d})   : vx={m_in[0]:.3f}  vy={m_in[1]:.3f}  vz={m_in[2]:.3f}  yr={m_in[3]:.3f}")
    if errs_out_fov:
        m_out = np.mean(np.abs(errs_out_fov), axis=0)
        print(f"MAE  Out-FOV ({len(errs_out_fov):4d})   : vx={m_out[0]:.3f}  vy={m_out[1]:.3f}  vz={m_out[2]:.3f}  yr={m_out[3]:.3f}")
    print(f"Mean Pred Yaw-Rate    : {mean_pred_yaw:+.3f} rad/s (near 0 = no left/right bias)")
    if yaw_acc is not None:
        print(f"Yaw Sign Accuracy     : {yaw_matches}/{yaw_total} ({yaw_acc:.1f} %)")
    if vy_acc is not None:
        print(f"Vy  Sign Accuracy     : {vy_matches}/{vy_total} ({vy_acc:.1f} %)")
    if sym_pct is not None:
        status = "PASS" if sym_pct >= 75.0 else "FAIL (suspected visual collapse or directional bias)"
        print(f"Mirror Symmetry       : {mirror_flips}/{mirror_total} ({sym_pct:.1f} %) -> {status}")

    if args.save_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_report)), exist_ok=True)
        report = {
            "dataset": args.dataset,
            "split": args.split,
            "num_samples": len(eval_indices),
            "mae_vision_only": mae_vis.round(4).tolist(),
            "rmse_vision_only": rmse_vis.round(4).tolist(),
            "mae_full_state": mae_full.round(4).tolist(),
            "mean_pred_yaw_rate": round(mean_pred_yaw, 4),
            "yaw_sign_accuracy_pct": round(yaw_acc, 2) if yaw_acc is not None else None,
            "vy_sign_accuracy_pct": round(vy_acc, 2) if vy_acc is not None else None,
            "mirror_symmetry_pct": round(sym_pct, 2) if sym_pct is not None else None,
        }
        with open(args.save_report, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[EVAL] Report saved to {args.save_report}")


if __name__ == "__main__":
    main()
