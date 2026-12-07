"""
Training script for AeroFlowVLA (SmolVLM-500M + LoRA + AttentionPool + OT-CFM).

Key anti-collapse safeguards:
  1. Contiguous temporal train/val split with a safety gap (no overlapping frame leakage).
  2. Physically consistent horizontal-flip augmentation (eliminates left/right bias).
  3. No action-history shortcut; 50% proprioception dropout during training.
  4. Best checkpoint selected strictly on vision-only validation loss (proprio = 0).
"""

import csv
import json
import os
import random
import shutil
import time
from datetime import datetime

import requests
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

from model_vla import (
    AeroFlowVLA,
    CHUNK_SIZE,
    build_aux_target_vector,
    build_proprio_vector,
    normalize_actions,
    save_head_config,
)


def load_dotenv(env_path: str = ".env") -> None:
    """Zero-dependency .env loader so secrets (e.g. NTFY_TOPIC) stay out of git."""
    for candidate in (env_path, os.path.join("..", env_path)):
        if os.path.isfile(candidate):
            with open(candidate, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))
            break


load_dotenv()

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
DATASET_DIR = os.getenv("DATASET_DIR", "/content/episode_002")
CKPT_DIR = os.getenv("CKPT_DIR", "checkpoints/flow_vla_v3")

# Enable SmolVLM high-res multi-tile splitting by default so a small drone
# in a 60 deg FOV is not lost to aggressive downsampling.
DO_IMAGE_SPLITTING = os.getenv("DO_IMAGE_SPLITTING", "1") == "1"

# Action head architecture selector: "mlp" (FlowActionHead) or "transformer" (TransformerActionExpert)
HEAD_TYPE = os.getenv("HEAD_TYPE", "mlp").lower()
EXPERT_LAYERS = int(os.getenv("EXPERT_LAYERS", "4"))  # Used when HEAD_TYPE="transformer"

FRAME_DELTA = 2       # 2 steps at 5 Hz = 0.4 s gap between img_prev and img_curr
SKIP_START_STEPS = 20 # Skip initial takeoff/settling frames
STATE_DROPOUT = 0.5   # 50% proprioception dropout during training
FLIP_PROB = 0.5       # 50% horizontal-flip augmentation during training

# Multi-tile splitting produces more visual tokens -> smaller micro-batch size
# with gradient accumulation to preserve effective batch size = 32.
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
GRAD_ACCUM_STEPS = int(os.getenv("GRAD_ACCUM_STEPS", "4"))
EPOCHS = int(os.getenv("EPOCHS", "80"))
PATIENCE = 12         # Early stopping patience on vision-only val loss
LR_LORA = 2e-4
LR_HEAD = 4e-4
VAL_SPLIT = 0.15
SEED = 42

PROMPT_TEXT = (
    "You are an autonomous interceptor drone. "
    "Given the previous and current camera frames, output the velocity control chunk "
    "to intercept the target drone, or rotate in place to search if the target is not visible."
)

# Optional Google Drive backup (for Colab) and ntfy push notification
DRIVE_ROOT_DIR = os.getenv("DRIVE_ROOT_DIR", "/content/drive/MyDrive/vla_checkpoints/run_v3")
DRIVE_BEST_DIR = os.path.join(DRIVE_ROOT_DIR, "best_checkpoint")
DRIVE_LOG_CSV = os.path.join(DRIVE_ROOT_DIR, "training_log.csv")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_epoch_to_drive(
    epoch: int,
    train_loss: float,
    val_loss_full: float,
    val_loss_vision: float,
    is_best: bool,
) -> None:
    """Appends epoch metrics to training_log.csv on Google Drive if mounted."""
    if not os.path.exists("/content/drive/MyDrive"):
        return

    os.makedirs(DRIVE_ROOT_DIR, exist_ok=True)
    file_exists = os.path.isfile(DRIVE_LOG_CSV)

    with open(DRIVE_LOG_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["timestamp", "epoch", "train_loss", "val_loss_full", "val_loss_vision", "is_best"]
            )
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            epoch,
            f"{train_loss:.6f}",
            f"{val_loss_full:.6f}",
            f"{val_loss_vision:.6f}",
            "YES" if is_best else "",
        ])


def backup_best_to_drive(
    local_path: str,
    epoch: int,
    train_loss: float,
    val_loss_full: float,
    val_loss_vision: float,
) -> None:
    """Copies the best checkpoint and summary metadata to Google Drive if mounted."""
    if not os.path.exists("/content/drive/MyDrive"):
        return

    os.makedirs(DRIVE_ROOT_DIR, exist_ok=True)
    if os.path.isdir(local_path):
        shutil.copytree(local_path, DRIVE_BEST_DIR, dirs_exist_ok=True)
    else:
        os.makedirs(DRIVE_BEST_DIR, exist_ok=True)
        shutil.copy2(local_path, DRIVE_BEST_DIR)

    info_path = os.path.join(DRIVE_BEST_DIR, "best_info.txt")
    with open(info_path, "w") as f:
        f.write(
            f"Timestamp:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Epoch:           {epoch}\n"
            f"Train Loss:      {train_loss:.6f}\n"
            f"Val Loss (Full): {val_loss_full:.6f}\n"
            f"Val Loss (Vis):  {val_loss_vision:.6f}\n"
        )


def notify_best(epoch: int, train_loss: float, val_loss_vision: float) -> None:
    if not NTFY_TOPIC:
        return
    try:
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=f"Epoch {epoch:03d} | Train: {train_loss:.4f} | Val(Vision): {val_loss_vision:.4f}".encode(
                "utf-8"
            ),
            headers={"Title": "VLA: New Best Checkpoint"},
            timeout=5,
        )
    except Exception as e:
        print(f"[NOTIFY] Error: {e}")


def notify_done(last_epoch: int, best_val_vision: float, reason: str) -> None:
    if not NTFY_TOPIC:
        return
    try:
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=(
                f"Finished after epoch {last_epoch:03d} ({reason}) | "
                f"Best Val(Vision): {best_val_vision:.4f}"
            ).encode("utf-8"),
            headers={"Title": "VLA: Training Finished"},
            timeout=5,
        )
    except Exception as e:
        print(f"[NOTIFY] Error: {e}")


# ==========================================
# DATASET (2 FRAMES + PROPRIO + CHUNK + FLIP AUGMENTATION)
# ==========================================
def load_valid_indices(
    dataset_dir: str,
    frame_delta: int = FRAME_DELTA,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[list[dict], list[int]]:
    """Loads metadata.jsonl and returns all contiguous, gap-free training window indices."""
    meta_path = os.path.join(dataset_dir, "metadata.jsonl")
    with open(meta_path, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]

    start_idx = max(frame_delta, SKIP_START_STEPS)
    end_idx = len(records) - chunk_size
    valid_indices = []

    for i in range(start_idx, end_idx):
        if records[i + chunk_size - 1]["step"] - records[i - frame_delta]["step"] == (
            chunk_size - 1 + frame_delta
        ):
            valid_indices.append(i)

    return records, valid_indices


class InterceptorDataset(Dataset):
    """
    Returns per sample:
      - images: [img_prev, img_curr] separated by FRAME_DELTA steps
      - proprio_state: normalized 6-D proprioception vector (no action history)
      - actions: [CHUNK_SIZE, 4] ground-truth action chunk

    When `augment=True`, applies physically consistent horizontal flipping with
    probability `FLIP_PROB`: both images are flipped left-to-right while negating
    lateral velocity (vy), roll, and yaw_rate in proprioception and action labels.
    """

    def __init__(
        self,
        dataset_dir: str,
        records: list[dict],
        indices: list[int],
        frame_delta: int = FRAME_DELTA,
        chunk_size: int = CHUNK_SIZE,
        augment: bool = False,
    ):
        self.img_dir = os.path.join(dataset_dir, "images")
        self.records = records
        self.indices = indices
        self.frame_delta = frame_delta
        self.chunk_size = chunk_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        i = self.indices[idx]
        rec_prev = self.records[i - self.frame_delta]
        rec_curr = self.records[i]

        img_prev = Image.open(os.path.join(self.img_dir, rec_prev["image"])).convert("RGB")
        img_curr = Image.open(os.path.join(self.img_dir, rec_curr["image"])).convert("RGB")

        proprio = list(rec_curr["state"])  # [vx_body, vy_body, vz, roll, pitch, yaw_rate]
        action_chunk = [list(self.records[i + k]["action"]) for k in range(self.chunk_size)]

        # Optional auxiliary target-localization supervision (present in datasets recorded by oracle.py)
        has_aux = "target_rel" in rec_curr
        aux_vec = (
            build_aux_target_vector(rec_curr["target_rel"], bool(rec_curr.get("in_fov", True)))
            if has_aux
            else None
        )

        if self.augment and random.random() < FLIP_PROB:
            img_prev = img_prev.transpose(Image.FLIP_LEFT_RIGHT)
            img_curr = img_curr.transpose(Image.FLIP_LEFT_RIGHT)
            # Mirroring left <-> right in NED/body frame negates vy (1), roll (3), yaw_rate (5)
            proprio[1] = -proprio[1]
            proprio[3] = -proprio[3]
            proprio[5] = -proprio[5]
            for act in action_chunk:
                act[1] = -act[1]  # vy_body
                act[3] = -act[3]  # yaw_rate
            if aux_vec is not None:
                aux_vec[0] = -aux_vec[0]  # rel_yaw_norm flips sign on horizontal mirror

        proprio_norm = build_proprio_vector(proprio)

        sample = {
            "images": [img_prev, img_curr],
            "proprio_state": torch.tensor(proprio_norm, dtype=torch.float32),
            "actions": torch.tensor(action_chunk, dtype=torch.float32),
        }
        if aux_vec is not None:
            sample["aux_target"] = torch.tensor(aux_vec, dtype=torch.float32)
        return sample


def make_collate_fn(processor):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": PROMPT_TEXT},
            ],
        }
    ]
    prompt_str = processor.apply_chat_template(messages, add_generation_prompt=False)

    def collate_fn(batch):
        images_batch = [item["images"] for item in batch]
        texts_batch = [prompt_str] * len(batch)

        inputs = processor(
            text=texts_batch,
            images=images_batch,
            return_tensors="pt",
            padding=True,
        )

        proprio_state = torch.stack([item["proprio_state"] for item in batch], dim=0)
        actions = torch.stack([item["actions"] for item in batch], dim=0)
        actions_norm = normalize_actions(actions)
        aux_targets = (
            torch.stack([item["aux_target"] for item in batch], dim=0)
            if all("aux_target" in item for item in batch)
            else None
        )

        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "pixel_values": inputs["pixel_values"],
            "pixel_attention_mask": inputs.get("pixel_attention_mask", None),
            "proprio_state": proprio_state,
            "actions_norm": actions_norm,
            "aux_targets": aux_targets,
        }

    return collate_fn


# ==========================================
# TRAINING LOOP
# ==========================================
def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    print(
        f"[TRAIN] Device: {device} | Dtype: {dtype} | Head: {HEAD_TYPE}"
        f"{f' ({EXPERT_LAYERS}L)' if HEAD_TYPE == 'transformer' else ''} | "
        f"ImageSplitting: {DO_IMAGE_SPLITTING} | Batch: {BATCH_SIZE}x{GRAD_ACCUM_STEPS}"
    )

    # 1. Load processor and VLM backbone
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.do_image_splitting = DO_IMAGE_SPLITTING
    if not DO_IMAGE_SPLITTING:
        # Prevent Idefics3ImageProcessor from upscaling images to default longest_edge=2048
        # on CPU before encoding (fixes ~1.9s/batch CPU bottleneck in both training & inference).
        processor.image_processor.size = {"longest_edge": 512}

    base_vlm = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    ).to(device)

    # Only enable gradient checkpointing when high-res image splitting is active
    # (at DO_IMAGE_SPLITTING=False, VRAM stays well under 8 GB and training is ~25% faster).
    if DO_IMAGE_SPLITTING:
        base_vlm.config.use_cache = False
        base_vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_vlm.enable_input_require_grads()

    # Apply LoRA to text attention (q,k,v,o_proj), SigLIP vision attention (out_proj),
    # and the multimodal connector projection (proj) so spatial features propagate cleanly.
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "proj"],
        bias="none",
    )
    vlm = get_peft_model(base_vlm, lora_cfg)
    vlm.print_trainable_parameters()

    cond_dim = base_vlm.config.text_config.hidden_size
    model = AeroFlowVLA(
        vlm=vlm,
        cond_dim=cond_dim,
        head_type=HEAD_TYPE,
        expert_layers=EXPERT_LAYERS,
    ).to(device)

    # 2. Contiguous temporal train/val split (prevents overlapping-frame data leakage)
    records, valid_indices = load_valid_indices(DATASET_DIR)
    gap = CHUNK_SIZE + FRAME_DELTA
    split_pos = int(len(valid_indices) * (1.0 - VAL_SPLIT))
    train_indices = valid_indices[: max(1, split_pos - gap)]
    val_indices = valid_indices[split_pos:]

    print(
        f"[DATA] Loaded {len(records)} frames | "
        f"Train: {len(train_indices)} chunks | Val: {len(val_indices)} chunks (gap={gap})"
    )

    train_ds = InterceptorDataset(DATASET_DIR, records, train_indices, augment=True)
    val_ds = InterceptorDataset(DATASET_DIR, records, val_indices, augment=False)

    collate = make_collate_fn(processor)
    num_workers = min(8, os.cpu_count() or 4)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    # 3. Optimizer and cosine LR scheduler
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.vlm.parameters() if p.requires_grad], "lr": LR_LORA},
            {"params": model.action_head.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    best_val_vision = float("inf")
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        # --- Training ---
        model.train()
        train_loss_sum = 0.0
        optimizer.zero_grad(set_to_none=True)
        epoch_t0 = time.perf_counter()
        total_steps = len(train_loader)
        log_every = max(1, total_steps // 10)  # Print ~10 progress updates per epoch

        for step, batch in enumerate(train_loader, start=1):
            proprio = batch["proprio_state"].to(device)
            drop_mask = torch.rand(proprio.size(0), 1, device=device) < STATE_DROPOUT
            proprio = proprio.masked_fill(drop_mask, 0.0)

            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                loss = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    pixel_values=batch["pixel_values"].to(device, dtype=dtype),
                    pixel_attention_mask=(
                        batch["pixel_attention_mask"].to(device)
                        if batch["pixel_attention_mask"] is not None
                        else None
                    ),
                    proprio_state=proprio,
                    target_actions_norm=batch["actions_norm"].to(device),
                    aux_targets=(
                        batch["aux_targets"].to(device)
                        if batch["aux_targets"] is not None
                        else None
                    ),
                )
                loss_scaled = loss / GRAD_ACCUM_STEPS

            scaler.scale(loss_scaled).backward()
            train_loss_sum += loss.item()

            if step % GRAD_ACCUM_STEPS == 0 or step == total_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if step % log_every == 0 or step == total_steps:
                elapsed = time.perf_counter() - epoch_t0
                eta = (elapsed / step) * (total_steps - step)
                print(
                    f"  [Epoch {epoch:03d}] Step {step:4d}/{total_steps} | "
                    f"Loss: {train_loss_sum / step:.4f} | {elapsed:.0f}s elapsed, ETA {eta:.0f}s",
                    flush=True,
                )

        scheduler.step()
        avg_train = train_loss_sum / max(1, len(train_loader))

        # --- Validation (full state AND vision-only with zeroed proprioception) ---
        model.eval()
        val_full_sum = 0.0
        val_vis_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                pixel_attention_mask = (
                    batch["pixel_attention_mask"].to(device)
                    if batch["pixel_attention_mask"] is not None
                    else None
                )
                proprio = batch["proprio_state"].to(device)
                zeros_proprio = torch.zeros_like(proprio)
                target_norm = batch["actions_norm"].to(device)
                aux_targets = (
                    batch["aux_targets"].to(device)
                    if batch["aux_targets"] is not None
                    else None
                )

                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                    loss_full = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        pixel_attention_mask=pixel_attention_mask,
                        proprio_state=proprio,
                        target_actions_norm=target_norm,
                        aux_targets=aux_targets,
                    )
                    loss_vis = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        pixel_attention_mask=pixel_attention_mask,
                        proprio_state=zeros_proprio,
                        target_actions_norm=target_norm,
                        aux_targets=aux_targets,
                    )
                val_full_sum += loss_full.item()
                val_vis_sum += loss_vis.item()

        avg_val_full = val_full_sum / max(1, len(val_loader))
        avg_val_vis = val_vis_sum / max(1, len(val_loader))

        # Save best checkpoint strictly based on vision-only validation loss
        marker = ""
        is_best = avg_val_vis < best_val_vision

        if is_best:
            best_val_vision = avg_val_vis
            no_improve = 0
            model.vlm.save_pretrained(os.path.join(CKPT_DIR, "vlm_lora"))
            torch.save(model.action_head.state_dict(), os.path.join(CKPT_DIR, "action_head.pt"))
            save_head_config(CKPT_DIR, HEAD_TYPE, EXPERT_LAYERS)
            processor.save_pretrained(os.path.join(CKPT_DIR, "processor"))
            marker = "  <-- BEST (Vision)"
            backup_best_to_drive(CKPT_DIR, epoch, avg_train, avg_val_full, avg_val_vis)
            notify_best(epoch, avg_train, avg_val_vis)
        else:
            no_improve += 1

        log_epoch_to_drive(epoch, avg_train, avg_val_full, avg_val_vis, is_best)
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | Train: {avg_train:.4f} | "
            f"Val(Full): {avg_val_full:.4f} | Val(Vision): {avg_val_vis:.4f}{marker}"
        )

        if no_improve >= PATIENCE:
            print(
                f"[TRAIN] Early stopping after {PATIENCE} epochs without improvement. "
                f"Best vision val loss: {best_val_vision:.4f}"
            )
            notify_done(epoch, best_val_vision, "early stopping")
            return

    notify_done(EPOCHS, best_val_vision, "all epochs completed")


if __name__ == "__main__":
    main()
