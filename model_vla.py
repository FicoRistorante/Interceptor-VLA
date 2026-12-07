"""
AeroFlowVLA: Vision-Language-Action model supporting two swappable OT-CFM action heads:
  1. `mlp`         (`FlowActionHead`): Compact MLP flow head conditioned on AttentionPool.
  2. `transformer` (`TransformerActionExpert`): Pi0 / SmolVLA-style Transformer decoder
     with dedicated Action Tokens, a State Token, Self-Attention across chunk steps,
     and Cross-Attention directly into all VLM sequence tokens.
"""

import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# CONSTANTS & SCALING
# ==========================================
# All action and proprioception scales must match oracle.py and vla_remote_client.py.
ACTION_DIM = 4        # [vx_body, vy_body, vz_world_ned, yaw_rate]
CHUNK_SIZE = 8        # 8 future steps at 0.2 s each (= 1.6 s prediction horizon)
PROPRIO_DIM = 6       # [vx_body, vy_body, vz_ned, roll, pitch, yaw_rate]

# IMPORTANT: Action history is intentionally excluded from the state vector.
# Feeding previous oracle actions back into an imitation-learning policy causes
# causal confusion: the action head learns to extrapolate past actions instead
# of attending to the camera frames (visual collapse).
STATE_DIM = PROPRIO_DIM

ACTION_SCALES = [6.0, 6.0, 2.5, 2.5]                      # vx, vy, vz, yaw_rate
PROPRIO_SCALES = [6.0, 6.0, 2.5, math.pi, math.pi, 2.5]   # vx, vy, vz, roll, pitch, yaw_rate

# Camera half-FOV normalization constants for the auxiliary target-localization head
AUX_DIM = 4  # [rel_yaw_norm, rel_elev_norm, inv_dist, in_fov]
HFOV_HALF_RAD = math.radians(30.0)  # x500_mono_cam ~60 deg horizontal FOV
VFOV_HALF_RAD = math.radians(22.5)  # x500_mono_cam ~45 deg vertical FOV


def build_aux_target_vector(target_rel: list[float], in_fov: bool) -> list[float]:
    """
    Normalizes ground-truth relative target geometry for the auxiliary localization head:
      - rel_yaw_norm  in [-1.5, 1.5] (-1 = left image edge, +1 = right image edge)
      - rel_elev_norm in [-1.5, 1.5] (-1 = bottom image edge, +1 = top image edge)
      - inv_dist      in [0.0, 1.0]  (1 / max(dist_m, 1.0))
      - in_fov        in {0.0, 1.0}
    """
    rel_yaw, rel_elev, dist_xy = target_rel
    rel_yaw_norm = max(-1.5, min(1.5, float(rel_yaw) / HFOV_HALF_RAD))
    rel_elev_norm = max(-1.5, min(1.5, float(rel_elev) / VFOV_HALF_RAD))
    inv_dist = max(0.0, min(1.0, 1.0 / max(float(dist_xy), 1.0)))
    return [rel_yaw_norm, rel_elev_norm, inv_dist, 1.0 if in_fov else 0.0]


def normalize_actions(actions: torch.Tensor) -> torch.Tensor:
    """Normalizes physical actions (m/s, rad/s) to [-1, 1]."""
    scales = torch.tensor(ACTION_SCALES, device=actions.device, dtype=actions.dtype)
    return torch.clamp(actions / scales, -1.0, 1.0)


def denormalize_actions(actions_norm: torch.Tensor) -> torch.Tensor:
    """Scales normalized actions [-1, 1] back to physical units (m/s, rad/s)."""
    scales = torch.tensor(ACTION_SCALES, device=actions_norm.device, dtype=actions_norm.dtype)
    return actions_norm * scales


def build_proprio_vector(proprio: list[float]) -> list[float]:
    """
    Normalizes the 6-D proprioception vector to [-1, 1]:
      [vx_body, vy_body, vz_ned, roll, pitch, yaw_rate]
    """
    return [
        max(-1.0, min(1.0, float(p) / s))
        for p, s in zip(proprio, PROPRIO_SCALES)
    ]


# ==========================================
# ATTENTION POOLING OVER VLM TOKENS
# ==========================================
class AttentionPool(nn.Module):
    """
    Computes a learned attention-weighted summary over ALL valid VLM sequence tokens
    (including spatial vision tokens from both camera frames).

    Why not extract only the final text token?
    Squeezing two camera frames through a single end-of-utterance token creates a
    severe bottleneck for small objects (such as a distant drone in a 60 deg FOV).
    Attention pooling lets the action head directly attend to relevant image patches.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.attn_score = nn.Linear(out_dim, 1)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, SeqLen, in_dim], attention_mask: [B, SeqLen]
        h = self.proj(hidden_states)                         # [B, SeqLen, out_dim]
        logits = self.attn_score(h).squeeze(-1)              # [B, SeqLen]
        logits = logits.masked_fill(attention_mask == 0, -1e4)
        weights = F.softmax(logits, dim=-1).unsqueeze(-1)    # [B, SeqLen, 1]
        return (h * weights).sum(dim=1)                      # [B, out_dim]


# ==========================================
# FLOW-MATCHING ACTION HEAD (OT-CFM)
# ==========================================
class SinusoidalTimeEmb(nn.Module):
    """
    Sinusoidal time embedding for continuous flow time t in [0, 1].
    Scales t by `time_scale=1000.0` so the sinusoidal frequencies span useful phases
    across [0, 1] rather than collapsing to nearly constant values.
    """

    def __init__(self, dim: int = 64, time_scale: float = 1000.0):
        super().__init__()
        self.dim = dim
        self.time_scale = time_scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half
        )
        args = (t * self.time_scale)[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowActionHead(nn.Module):
    """
    Optimal-Transport Conditional Flow Matching (OT-CFM) action head.
    Learns a velocity field v_theta(x_t, t | vision, state) transporting Gaussian
    noise x_0 ~ N(0, I) along straight paths to the target action chunk x_1.
    """

    def __init__(
        self,
        cond_dim: int,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        chunk_size: int = CHUNK_SIZE,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.flat_action_dim = action_dim * chunk_size

        # Stored inside FlowActionHead so action_head.pt automatically includes it
        self.token_pool = AttentionPool(in_dim=cond_dim, out_dim=hidden_dim)

        # Auxiliary target-localization head: forces VLM + AttentionPool to localize
        # the target drone in image coordinates from epoch 1 onward.
        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, AUX_DIM),
        )

        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(64, time_scale=1000.0),
            nn.Linear(64, 64),
            nn.SiLU(),
        )

        in_dim = self.flat_action_dim + hidden_dim + 64 + 64
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.flat_action_dim),
        )

    def pool_vlm_tokens(
        self,
        vlm_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pools VLM hidden states once prior to Euler integration."""
        return self.token_pool(vlm_tokens, attention_mask)

    def forward_velocity(
        self,
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
        pooled_cond: torch.Tensor,
        proprio_state: torch.Tensor,
    ) -> torch.Tensor:
        bsz = noisy_actions.shape[0]
        x_flat = noisy_actions.reshape(bsz, self.flat_action_dim)

        s_emb = self.state_encoder(proprio_state)
        t_emb = self.time_mlp(t)

        h = torch.cat([x_flat, pooled_cond, s_emb, t_emb], dim=-1)
        pred_vel = self.net(h)
        return pred_vel.reshape(bsz, self.chunk_size, self.action_dim)

    def compute_loss(
        self,
        vlm_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio_state: torch.Tensor,
        target_actions_norm: torch.Tensor,
        aux_targets: torch.Tensor | None = None,
        aux_weight: float = 0.3,
    ) -> torch.Tensor:
        """
        OT-CFM training objective + optional auxiliary target-localization loss:
          x_t = (1 - t) * x_0 + t * x_1
          target_vel = x_1 - x_0
          loss = MSE(v_theta(x_t, t, cond), target_vel) + aux_weight * aux_loss
        """
        bsz = target_actions_norm.shape[0]
        device = target_actions_norm.device
        dtype = target_actions_norm.dtype

        pooled_cond = self.pool_vlm_tokens(vlm_tokens, attention_mask)

        x0 = torch.randn_like(target_actions_norm)
        x1 = target_actions_norm
        t = torch.rand(bsz, device=device, dtype=dtype)
        t_view = t[:, None, None]

        xt = (1.0 - t_view) * x0 + t_view * x1
        target_vel = x1 - x0

        pred_vel = self.forward_velocity(xt, t, pooled_cond, proprio_state)
        flow_loss = F.mse_loss(pred_vel, target_vel)

        if aux_targets is None:
            return flow_loss

        aux_pred = self.aux_head(pooled_cond)
        in_fov = aux_targets[:, 3]
        fov_bce = F.binary_cross_entropy_with_logits(aux_pred[:, 3], in_fov)

        # Regress bearing/elevation/inverse-distance only when the target is visible
        reg_per_sample = F.smooth_l1_loss(
            aux_pred[:, :3], aux_targets[:, :3], reduction="none"
        ).mean(dim=-1)
        vis_count = in_fov.sum().clamp(min=1.0)
        reg_loss = (reg_per_sample * in_fov).sum() / vis_count

        return flow_loss + aux_weight * (fov_bce + reg_loss)

    @torch.no_grad()
    def sample(
        self,
        vlm_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio_state: torch.Tensor,
        num_steps: int = 10,
        seed: int = 42,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Euler integration from t=0 (Gaussian noise) to t=1 (action chunk)."""
        bsz = vlm_tokens.shape[0]
        device = vlm_tokens.device
        dtype = vlm_tokens.dtype

        # Pool VLM tokens once instead of repeating inside the Euler loop
        pooled_cond = self.pool_vlm_tokens(vlm_tokens, attention_mask)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(
            (bsz, self.chunk_size, self.action_dim),
            generator=gen,
            device=device,
            dtype=dtype,
        )
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((bsz,), i * dt, device=device, dtype=dtype)
            vel = self.forward_velocity(x, t, pooled_cond, proprio_state)
            x = x + vel * dt

        actions_norm = torch.clamp(x, -1.0, 1.0)
        if return_aux:
            return actions_norm, self.aux_head(pooled_cond)
        return actions_norm


# ==========================================
# TRANSFORMER ACTION EXPERT (PI0 / SMOLVLA STYLE)
# ==========================================
class TransformerActionExpert(nn.Module):
    """
    Transformer-based OT-CFM Action Expert (inspired by Pi0 / SmolVLA).

    Architecture & terminology:
      - Action Tokens [B, CHUNK_SIZE, d_model]: Each future action step k in 0..7 is
        embedded independently via Linear(4 -> d_model) + learned step positional embedding.
      - State Token [B, 1, d_model]: The 6-D proprioception vector is projected into a
        single token prepended to the action tokens (sequence length = 1 + 8 = 9).
      - Time Conditioning: Continuous flow time t in [0, 1] is embedded via scaled
        SinusoidalTimeEmb and added to all tokens before decoding.
      - Self-Attention: All 9 tokens ([State, Act_0 .. Act_7]) attend to each other so
        the predicted 8-step trajectory is temporally smooth and physically consistent.
      - Cross-Attention: Action and state tokens attend directly over ALL valid VLM
        hidden states (memory), avoiding any single-vector bottleneck for small targets.
      - Auxiliary Head: Shares an AttentionPool over VLM memory to supervise target
        localization (rel_yaw, rel_elev, 1/dist, in_fov) from epoch 1 onward.
    """

    def __init__(
        self,
        cond_dim: int,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        chunk_size: int = CHUNK_SIZE,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.d_model = d_model

        # Project VLM hidden states once into the expert's d_model space (KV memory)
        self.vlm_proj = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # Auxiliary localization head (operates on attention-pooled VLM memory)
        self.token_pool = AttentionPool(in_dim=d_model, out_dim=d_model)
        self.aux_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Linear(64, AUX_DIM),
        )

        # Tokenizers for noisy action chunk, proprioception state, and flow time t
        self.action_in = nn.Linear(action_dim, d_model)
        self.state_in = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Learned temporal step embeddings for Action Tokens 0..CHUNK_SIZE-1
        self.action_pos_emb = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(64, time_scale=1000.0),
            nn.Linear(64, d_model),
            nn.SiLU(),
        )

        # Pre-LayerNorm Transformer Decoder stack (Self-Attention + Cross-Attention + FFN)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.action_out = nn.Linear(d_model, action_dim)

    def encode_memory(self, vlm_tokens: torch.Tensor) -> torch.Tensor:
        """Projects VLM hidden states once before the 10-step Euler refinement loop."""
        return self.vlm_proj(vlm_tokens)  # [B, SeqLen, d_model]

    def forward_velocity(
        self,
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        proprio_state: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Build [State Token | Action Token 0..7] sequence: [B, 1 + CHUNK_SIZE, d_model]
        state_tok = self.state_in(proprio_state).unsqueeze(1)
        act_toks = self.action_in(noisy_actions) + self.action_pos_emb
        tokens = torch.cat([state_tok, act_toks], dim=1)

        # 2. Inject continuous flow time t into all tokens
        t_emb = self.time_mlp(t).unsqueeze(1)
        tokens = tokens + t_emb

        # 3. Self-Attention across [State, Actions] + Cross-Attention over all VLM tokens
        decoded = self.decoder(
            tgt=tokens,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        # 4. Drop leading State Token and project the 8 Action Tokens to velocity field
        act_out = self.out_norm(decoded[:, 1:, :])
        return self.action_out(act_out)  # [B, CHUNK_SIZE, ACTION_DIM]

    def compute_loss(
        self,
        vlm_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio_state: torch.Tensor,
        target_actions_norm: torch.Tensor,
        aux_targets: torch.Tensor | None = None,
        aux_weight: float = 0.3,
    ) -> torch.Tensor:
        bsz = target_actions_norm.shape[0]
        device = target_actions_norm.device
        dtype = target_actions_norm.dtype

        memory = self.encode_memory(vlm_tokens)
        pad_mask = attention_mask == 0  # True where padded (PyTorch convention)

        x0 = torch.randn_like(target_actions_norm)
        x1 = target_actions_norm
        t = torch.rand(bsz, device=device, dtype=dtype)
        t_view = t[:, None, None]

        xt = (1.0 - t_view) * x0 + t_view * x1
        target_vel = x1 - x0

        pred_vel = self.forward_velocity(xt, t, memory, pad_mask, proprio_state)
        flow_loss = F.mse_loss(pred_vel, target_vel)

        if aux_targets is None:
            return flow_loss

        pooled_cond = self.token_pool(memory, attention_mask)
        aux_pred = self.aux_head(pooled_cond)
        in_fov = aux_targets[:, 3]
        fov_bce = F.binary_cross_entropy_with_logits(aux_pred[:, 3], in_fov)
        reg_per_sample = F.smooth_l1_loss(
            aux_pred[:, :3], aux_targets[:, :3], reduction="none"
        ).mean(dim=-1)
        vis_count = in_fov.sum().clamp(min=1.0)
        reg_loss = (reg_per_sample * in_fov).sum() / vis_count

        return flow_loss + aux_weight * (fov_bce + reg_loss)

    @torch.no_grad()
    def sample(
        self,
        vlm_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio_state: torch.Tensor,
        num_steps: int = 10,
        seed: int = 42,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz = vlm_tokens.shape[0]
        device = vlm_tokens.device
        dtype = vlm_tokens.dtype

        # Encode VLM memory once outside the Euler refinement loop
        memory = self.encode_memory(vlm_tokens)
        pad_mask = attention_mask == 0

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(
            (bsz, self.chunk_size, self.action_dim),
            generator=gen,
            device=device,
            dtype=dtype,
        )
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((bsz,), i * dt, device=device, dtype=dtype)
            vel = self.forward_velocity(x, t, memory, pad_mask, proprio_state)
            x = x + vel * dt

        actions_norm = torch.clamp(x, -1.0, 1.0)
        if return_aux:
            pooled_cond = self.token_pool(memory, attention_mask)
            return actions_norm, self.aux_head(pooled_cond)
        return actions_norm


# ==========================================
# CHECKPOINT CONFIG HELPERS
# ==========================================
def save_head_config(ckpt_dir: str, head_type: str, expert_layers: int) -> None:
    """Saves action-head metadata so inference/eval scripts auto-detect the head architecture."""
    cfg_path = os.path.join(ckpt_dir, "head_config.json")
    with open(cfg_path, "w") as f:
        json.dump({"head_type": head_type, "expert_layers": expert_layers}, f, indent=2)


def load_head_config(ckpt_dir: str) -> dict:
    """Loads head_config.json from a checkpoint (defaults to 'mlp' for legacy checkpoints)."""
    cfg_path = os.path.join(ckpt_dir, "head_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r") as f:
            return json.load(f)
    return {"head_type": "mlp", "expert_layers": 4}


# ==========================================
# END-TO-END VLA MODEL
# ==========================================
class AeroFlowVLA(nn.Module):
    """
    End-to-end Vision-Language-Action model:
      SmolVLM-500M (LoRA-finetuned) -> FlowActionHead (`mlp`) OR TransformerActionExpert (`transformer`).
    """

    def __init__(
        self,
        vlm: nn.Module,
        cond_dim: int,
        head_type: str = "mlp",
        expert_layers: int = 4,
    ):
        super().__init__()
        self.vlm = vlm
        self.head_type = head_type.lower()
        self.expert_layers = expert_layers

        if self.head_type == "transformer":
            self.action_head = TransformerActionExpert(
                cond_dim=cond_dim,
                state_dim=STATE_DIM,
                action_dim=ACTION_DIM,
                chunk_size=CHUNK_SIZE,
                num_layers=expert_layers,
            )
        elif self.head_type == "mlp":
            self.action_head = FlowActionHead(
                cond_dim=cond_dim,
                state_dim=STATE_DIM,
                action_dim=ACTION_DIM,
                chunk_size=CHUNK_SIZE,
            )
        else:
            raise ValueError(f"Unknown head_type '{head_type}'. Expected 'mlp' or 'transformer'.")

    def extract_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extracts all last-layer VLM hidden states in float32."""
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if pixel_attention_mask is not None:
            kwargs["pixel_attention_mask"] = pixel_attention_mask

        outputs = self.vlm(**kwargs)
        return outputs.hidden_states[-1].float()  # [B, SeqLen, Hidden]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        proprio_state: torch.Tensor,
        target_actions_norm: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        aux_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vlm_tokens = self.extract_tokens(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
        )
        return self.action_head.compute_loss(
            vlm_tokens=vlm_tokens,
            attention_mask=attention_mask,
            proprio_state=proprio_state.float(),
            target_actions_norm=target_actions_norm.float(),
            aux_targets=aux_targets.float() if aux_targets is not None else None,
        )

    @torch.no_grad()
    def predict_actions(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        proprio_state: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        num_steps: int = 10,
    ) -> torch.Tensor:
        vlm_tokens = self.extract_tokens(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
        )
        actions_norm = self.action_head.sample(
            vlm_tokens=vlm_tokens,
            attention_mask=attention_mask,
            proprio_state=proprio_state.float(),
            num_steps=num_steps,
        )
        return denormalize_actions(actions_norm)

    @torch.no_grad()
    def predict_actions_with_aux(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        proprio_state: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        num_steps: int = 10,
    ) -> tuple[torch.Tensor, dict]:
        """Returns physical action chunk plus auxiliary target-localization estimate (batch item 0)."""
        vlm_tokens = self.extract_tokens(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
        )
        actions_norm, aux_raw = self.action_head.sample(
            vlm_tokens=vlm_tokens,
            attention_mask=attention_mask,
            proprio_state=proprio_state.float(),
            num_steps=num_steps,
            return_aux=True,
        )
        a0 = aux_raw[0].float().cpu()
        inv_dist = float(torch.clamp(a0[2], 0.05, 1.0).item())
        aux_dict = {
            "rel_yaw_norm": round(float(a0[0].item()), 3),
            "rel_elev_norm": round(float(a0[1].item()), 3),
            "dist_est": round(1.0 / inv_dist, 2),
            "in_fov_prob": round(float(torch.sigmoid(a0[3]).item()), 3),
        }
        return denormalize_actions(actions_norm), aux_dict
