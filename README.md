# AeroFlow VLA-Interceptor

Autonomous quadrotor interception powered by an end-to-end **Vision-Language-Action (VLA)** policy with **Optimal-Transport Conditional Flow Matching (OT-CFM)**, a **50 Hz Rust CTBR Flight Core**, and a **PX4 / Gazebo multi-drone SITL simulation**.

This project demonstrates a complete robotics & embodied-AI stack: automated expert data generation via a geometric lead-pursuit oracle, LoRA fine-tuning of `SmolVLM-500M-Instruct` with continuous action chunking, automated offline mirror-symmetry verification, and real-time closed-loop flight control with hard safety envelopes.

---

## 1. System Architecture

All services run containerized via [`docker-compose.yaml`](docker-compose.yaml) (`network_mode: host`) and communicate over lightweight UDP/TCP interfaces:

```mermaid
flowchart LR
    subgraph SIM["Gazebo + PX4 SITL (Multi-Drone)"]
        INT["Interceptor (x500_mono_cam)\nMAVLink UDP 14540"]
        TGT["Target Drone (x500)\nMAVLink UDP 14541"]
        CAM["C++ gz_cam_bridge\nRaw RGB -> TCP 5558"]
    end

    subgraph CORE["Rust Flight Core (50 Hz)"]
        CTBR["CTBR Controller\n+ SafetyFilter + Watchdog"]
    end

    subgraph AI["Policy / Data Collection"]
        ORACLE["LeadPursuitOracle\n(oracle.py)"]
        CLIENT["VLA Client (20 Hz)\n(vla_remote_client.py / vla_inference.py)"]
        SERVER["AeroFlowVLA GPU Server\n(vla_server.py on Colab)"]
    end

    TGT_CTRL["Target Controller\n(target_drone.py)"]

    INT <-->|"MAVLink 14540"| CTBR
    TGT <-->|"MAVLink 14541"| TGT_CTRL
    CTBR -->|"Telemetry UDP 5556"| ORACLE
    CTBR -->|"Telemetry UDP 5556"| CLIENT
    TGT_CTRL -->|"Target Pos UDP 5557"| ORACLE
    CAM -->|"Raw RGB TCP 5558"| ORACLE
    CAM -->|"Raw RGB TCP 5558"| CLIENT
    ORACLE -->|"Body Vel UDP 5555"| CTBR
    CLIENT <-->|"HTTP /predict\n(2 Frames + Proprio)"| SERVER
    CLIENT -->|"Body Vel UDP 5555"| CTBR
    ORACLE -.->|"GO UDP 5559"| TGT_CTRL
    CLIENT -.->|"GO UDP 5559"| TGT_CTRL
```

### Network Port Map

| Port | Protocol | Direction | Payload |
| :--- | :--- | :--- | :--- |
| `14540` | UDP (MAVLink) | PX4 Interceptor ↔ Rust Core | Position, attitude, CTBR / velocity setpoints |
| `14541` | UDP (MAVLink) | PX4 Target ↔ `target_drone.py` | Target position setpoints & telemetry |
| `5555` | UDP (JSON) | Oracle / VLA Client → Rust Core | Velocity command `{vx, vy, vz, yaw_rate}` (Body-XY, NED-Z) |
| `5556` | UDP (JSON) | Rust Core → Oracle / VLA Client | Interceptor telemetry (NED position/velocity, Euler angles, yaw rate) |
| `5557` | UDP (JSON) | `target_drone.py` → `oracle.py` | Ground-truth target NED position (data collection only) |
| `5558` | TCP (Binary) | `gz_cam_bridge` → Python | 12-byte header `(width, height, len)` + raw RGB frame |
| `5559` | UDP (`"GO"`) | Oracle / VLA Client → Target | Synchronization trigger once the Interceptor reaches 8 m altitude |
| `5566` / `5567` | UDP (JSON) | Rust Core / Target → `eval/` | Telemetry mirror ports for passive closed-loop benchmarking |

---

## 2. Model Architecture (`AeroFlowVLA`)

Implemented in [`vla-training/model_vla.py`](vla-training/model_vla.py), `AeroFlowVLA` couples a pretrained Vision-Language Model with an attention-pooled visual context, an auxiliary target-localization head, and a generative OT-CFM Flow-Matching action head:

```mermaid
flowchart TD
    IMG["2 Camera Frames\nimg_prev (t - 0.4s) + img_curr (t)"] --> VLM
    TXT["Task Prompt\n(Intercept or Search)"] --> VLM

    subgraph VLM["SmolVLM-500M-Instruct (LoRA r=32, alpha=64)"]
        VIS["SigLIP Vision Encoder\n(do_image_splitting = True)"]
        CONN["Multimodal Connector\n(LoRA on proj)"]
        LLM["LLM Transformer Backbone\n(LoRA on q, k, v, o_proj)"]
        VIS --> CONN --> LLM
    end

    LLM -->|"All Hidden States\n[B, SeqLen, 960]"| POOL["AttentionPool (token_pool)\nLinear(960->256) + Masked Softmax"]
    POOL -->|"pooled_cond [B, 256]"| AUX["Auxiliary Localization Head\nMLP(256->64->4)"]
    AUX -->|"Training Loss (0.3x)\n& HUD Target Reticle"| AUX_OUT["rel_yaw, rel_elev,\n1/dist, in_fov"]

    PROPRIO["6-D Proprioception\n[vx, vy, vz, roll, pitch, yaw_rate]\n(No Action History)"] --> S_ENC["State MLP\n(6->64->64)"]
    TIME["Flow Time t in [0, 1]"] --> T_ENC["SinusoidalTimeEmb\n(scale=1000) + MLP(64)"]
    NOISE["Noisy Action Chunk x_t\n[B, 8, 4] -> Flat 32"] --> CAT

    POOL -->|"pooled_cond (256)"| CAT["Concat [416-D]"]
    S_ENC -->|"s_emb (64)"| CAT
    T_ENC -->|"t_emb (64)"| CAT

    CAT --> FLOW["OT-CFM Velocity Network\n3x Linear(256) + LayerNorm + SiLU"]
    FLOW -->|"10-Step Euler ODE\nt = 0 -> t = 1"| CHUNK["Physical Action Chunk [8 x 4]\n[[vx, vy, vz, yaw_rate], ...] (1.6 s)"]
```

### Swappable OT-CFM Action Heads (`HEAD_TYPE=mlp` vs. `HEAD_TYPE=transformer`)

`AeroFlowVLA` supports two interchangeable Flow-Matching action heads selected via the `HEAD_TYPE` environment variable (and automatically persisted in `head_config.json` inside each checkpoint):

| Property | `HEAD_TYPE=mlp` (`FlowActionHead`) | `HEAD_TYPE=transformer` (`TransformerActionExpert`) |
| :--- | :--- | :--- |
| **Inspiration** | Lightweight OT-CFM MLP baseline | $\pi_0$ / SmolVLA Action Expert |
| **Action Representation** | Flattened chunk (`8 × 4 = 32`) | 8 dedicated **Action Tokens** + learned step embeddings |
| **Proprioception** | Concatenated 64-D MLP embedding | Prepended **State Token** (`[State, Act_0 .. Act_7]`) |
| **Vision Conditioning** | Single 256-D `AttentionPool` vector | Direct **Cross-Attention** over all VLM sequence tokens |
| **Temporal Modeling** | Implicit via dense layers | Explicit **Self-Attention** across all 8 chunk steps |
| **Depth / Params** | 3 hidden layers (~0.25M params) | Configurable `EXPERT_LAYERS` (default `4` layers, ~3.2M params) |
| **10-Step Euler Latency** | ~1 ms on GPU | ~4–6 ms on GPU |

### Key Design Choices
1. **Two-Frame Temporal Input (`FRAME_DELTA = 2`, 0.4 s gap):** Provides implicit optical flow so the policy perceives both target bearing and relative motion.
2. **High-Resolution Image Splitting (`do_image_splitting = True`):** Prevents a small `x500` quadrotor at 4–10 m distance from vanishing into an aggressive single-tile downsampling grid.
3. **Attention Pooling (`AttentionPool`):** Aggregates all valid VLM sequence tokens (including spatial vision patches) instead of squeezing both images through a single end-of-utterance text token.
4. **No Action-History Shortcut:** Proprioception is strictly the 6-D physical state `[vx_body, vy_body, vz_ned, roll, pitch, yaw_rate]`. Excluding past oracle actions prevents *causal confusion* (copying the previous command instead of looking at the camera).
5. **OT-CFM Action Chunking:** Predicts an 8-step velocity chunk (1.6 s at 5 Hz) using straight Optimal-Transport conditional flow paths $x_t = (1 - t)x_0 + t x_1$ and a scaled sinusoidal time embedding (`time_scale = 1000.0`). At inference, 10 Euler steps integrate Gaussian noise into smooth physical commands, compensating for network latency by indexing into the chunk using `elapsed / STEP_DT`.
6. **Auxiliary Target-Localization Head (`aux_head`):** A lightweight auxiliary MLP attached to `pooled_cond` predicts `[rel_yaw_norm, rel_elev_norm, inv_dist, in_fov]` during training (`aux_weight = 0.3`). This forces the vision backbone and `AttentionPool` to localize the target drone from epoch 1, and renders a live red target-estimate reticle on `debug_hud.jpg` at inference.

---

## 3. Anti-Collapse Training Pipeline

[`vla-training/train_flow_vla.py`](vla-training/train_flow_vla.py) enforces four safeguards to guarantee genuine visual tracking:

* **Contiguous Temporal Train/Val Split:** First 85% train, last 15% validation, separated by a `CHUNK_SIZE + FRAME_DELTA` safety gap to prevent overlapping-frame leakage.
* **Physically Consistent Horizontal-Flip Augmentation (`FLIP_PROB = 0.5`):** Flips both camera frames left-to-right while negating `vy`, `roll`, and `yaw_rate` in proprioception and action chunks. Eliminates directional dataset bias and doubles effective data diversity.
* **50% Proprioception Dropout + Vision-Only Checkpoint Selection:** Validation tracks both `Val(Full)` and `Val(Vision)` (with zeroed proprioception). The best checkpoint is selected strictly on **`Val(Vision)`**.
* **Causal Oracle Search & DAgger Perturbations ([`data-gen/oracle.py`](data-gen/oracle.py)):** Out-of-FOV search turns toward the last seen bearing (causal, no ground-truth cheating), and gentle 20–30° yaw perturbations teach off-center recovery.

---

## 4. Coordinate Frames & Rust Flight Core

### Coordinate Conventions
* **Gazebo World:** ENU (East-North-Up). Interceptor spawns at `(0, 0, 0.5)`, Target at `(8, 0, 0.5)` (8 m East).
* **PX4 Local Frame:** NED (North-East-Down, negative `z` = altitude). The target spawn offset is therefore `OFFSET_X = 0.0, OFFSET_Y = 8.0`.
* **Policy Control Interface (`UDP 5555`):**
  * `vx`: body-forward velocity (m/s, clamped to $\pm 6.0$)
  * `vy`: body-right velocity (m/s, clamped to $\pm 6.0$)
  * `vz`: world-down velocity in NED (m/s, negative = climb, clamped to $\pm 2.5$)
  * `yaw_rate`: yaw angular velocity (rad/s, positive = clockwise/right, clamped to $\pm 2.5$)

### Hierarchical Control Levels

To decouple high-latency VLM inference from agile quadrotor stabilization, control is split into **four nested frequency layers**:

```mermaid
flowchart TD
    L1["Level 1: Vision-Language-Action Policy (2.5 - 5 Hz)\nAeroFlowVLA (vla_server.py / vla_inference.py)\nInput: 2 RGB frames + 6-D proprio -> Output: 8-step velocity chunk (1.6 s)"]
    L2["Level 2: Action-Chunk Dispatcher (20 Hz)\nvla_remote_client.py / vla_inference.py\nLatency-compensated chunk indexing + EMA smoothing + floor guard -> UDP 5555"]
    L3["Level 3: Real-Time Rust Flight Core (50 Hz)\nrust-flight-core (main.rs + safety.rs)\nSafetyFilter (speed, altitude, radius geofence) + 1.0 s Watchdog + CTBR Controller"]
    L4["Level 4: PX4 Low-Level Firmware (250 - 1000 Hz)\nPX4 SITL Inner Rate PID + Motor Mixer -> Gazebo Physics"]

    L1 -->|"Action Chunk [8 x 4]\n(HTTP / in-process)"| L2
    L2 -->|"Body Velocity Setpoint\n{vx, vy, vz, yaw_rate} (UDP 5555)"| L3
    L3 -->|"Collective Thrust & Body Rates\nSET_ATTITUDE_TARGET (MAVLink 14540)"| L4
    L4 -.->|"Telemetry: Pos, Vel, Attitude\n(MAVLink -> UDP 5556)"| L3
    L3 -.->|"State Feedback (UDP 5556)"| L2
```

### Rust Flight Core ([`rust-flight-core/src/main.rs`](rust-flight-core/src/main.rs) & [`safety.rs`](rust-flight-core/src/safety.rs))
Decouples high-level AI inference from 50 Hz low-level flight stabilization:
1. **Automated Arming & Takeoff:** Streams setpoints, arms PX4 in Offboard mode, and climbs safely to 8 m.
2. **Hard Safety Envelope (`SafetyFilter`):** Enforces horizontal/vertical velocity limits, yaw-rate bounds, altitude geofence (`2.5 m .. 50 m`), and horizontal radius geofence (`150 m`).
3. **Watchdog (1.0 s):** Automatically transitions to zero-velocity hover if commands stop arriving on UDP 5555.
4. **CTBR Controller (`CtbrController`):** Converts desired body velocities into collective thrust and body angular rates (`SET_ATTITUDE_TARGET`).

---

## 5. Quick Start

### Prerequisites & Configuration
* Linux host with Docker & Docker Compose (`xhost +local:docker` for Gazebo GUI)
* Google Colab GPU (T4 / L4 / A100) or local CUDA GPU for training and inference
* Copy `.env.example` to `.env` (gitignored) to configure optional secrets such as `NTFY_TOPIC` or custom defaults without committing credentials:
  ```bash
  cp .env.example .env
  ```

### Step 1: Collect Training Data with the Oracle
Runs the simulation in real time (`PX4_SIM_SPEED_FACTOR=1.0`) with randomized target maneuvers (`lissajous`, `jinking`, `stop_and_go`), automatically stops at `MAX_FRAMES`, and zips the dataset for Colab:

```bash
./run_pipeline.sh collect
```
*(Optional overrides: `DATASET_NAME=episode_003 MAX_FRAMES=3000 ./run_pipeline.sh collect`)*

### Step 2: Train `AeroFlowVLA` on Google Colab (or Local GPU)
Upload `vla-training/episode_002.zip` along with `model_vla.py`, `train_flow_vla.py`, and `eval_sanity.py`, then run:

```bash
unzip -q episode_002.zip -d /content/
DATASET_DIR=/content/episode_002 \
CKPT_DIR=checkpoints/flow_vla_v3 \
python3 train_flow_vla.py
```

Key environment variables:
* `HEAD_TYPE=transformer` (or `mlp` for the lightweight baseline; auto-detected at inference via `head_config.json`)
* `EXPERT_LAYERS=4` (number of Transformer decoder layers when `HEAD_TYPE=transformer`)
* `DO_IMAGE_SPLITTING=0` (single 512 px tile — fast training & real-time inference; set `1` for multi-tile high-res)
* `BATCH_SIZE=16`, `GRAD_ACCUM_STEPS=2` (effective batch size = 32)
* `EPOCHS=60`

### Step 3: Run Automated Offline Evaluation & Mirror-Symmetry Check
Verify that the policy genuinely uses visual input before flying in closed loop:

```bash
# Local checkpoint (full dataset or val split) + JSON report & Oracle-vs-VLA overlays:
python3 eval_sanity.py \
  --ckpt checkpoints/flow_vla_v3 \
  --dataset ../data-gen/episode_002 \
  --split val \
  --save-report ../eval/report.json \
  --save-vis ../eval/vis

# Or evaluate directly against a running Colab inference server:
python3 eval_sanity.py \
  --server-url https://<your-tunnel-url>.trycloudflare.com \
  --dataset ../data-gen/episode_002 \
  --split val --max-samples 100
```
Ensure **Mirror Symmetry ≥ 75% (`PASS`)** before moving to closed-loop flight.

### Step 4: Closed-Loop Flight Inference

#### Option A: Remote GPU on Google Colab + Local Simulation
1. On Colab, download `cloudflared` once and start the inference server:
   ```bash
   wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
   chmod +x cloudflared
   CKPT_DIR=checkpoints/flow_vla_v3 python3 vla_server.py
   ```
   *(Prefix with `!` inside a Colab notebook cell.)* Copy the printed `https://....trycloudflare.com` URL.
2. Locally, launch Gazebo, the Rust Flight Core, the Target Drone, and the VLA thin client:
   ```bash
   ./run_remote.sh https://<your-tunnel-url>.trycloudflare.com
   ```
3. Inspect the live trajectory HUD at `vla-training/debug_hud.jpg`.

#### Option B: Local GPU Inference
```bash
./run_pipeline.sh infer
```

### Step 5: Closed-Loop Flight Benchmarking
While either the Oracle or the VLA is flying in Gazebo, run the passive benchmark logger in a second terminal to record objective tracking KPIs (mean/median distance, time-in-FOV %, bearing error, collision count):

```bash
python3 eval/closed_loop_metrics.py --label vla_v3 --duration 60 --out eval/vla_v3.json
```

---

## 6. Repository Structure

```text
vla-interceptor/
├── .env.example                   # Environment & secrets template (copy to gitignored .env)
├── .gitignore                     # Excludes .env, build artifacts, datasets & checkpoints
├── docker-compose.yaml            # Orchestration for sim, Rust core, target, oracle & VLA
├── run_pipeline.sh                # Helper script for collect / infer / pack / stop
├── run_remote.sh                  # Launches sim + Rust core + target + remote thin client
├── docker/                        # Dockerfiles for Gazebo/PX4, Rust, Python, and VLA
├── eval/
│   └── closed_loop_metrics.py     # Passive closed-loop tracking KPI logger (UDP 5566/5567)
├── sim/
│   ├── start_multi_drone.sh       # Spawns Interceptor (x500_mono_cam), Target (x500) & bridge
│   └── gz_cam_bridge.cpp          # C++ Gazebo Transport -> TCP 5558 raw RGB streamer
├── rust-flight-core/
│   └── src/
│       ├── main.rs                # 50 Hz MAVLink node, CTBR controller & watchdog
│       └── safety.rs              # Velocity, altitude, and horizontal radius geofence
├── data-gen/
│   ├── oracle.py                  # Lead-pursuit oracle & async 5 Hz dataset recorder
│   └── target_drone.py            # Evasive target trajectories (Lissajous, jinking, stop-and-go)
└── vla-training/
    ├── model_vla.py               # AeroFlowVLA (SmolVLM + AttentionPool + OT-CFM FlowHead)
    ├── train_flow_vla.py          # Training (temporal split, flip augmentation, vision-val)
    ├── eval_sanity.py             # Automated offline evaluation & mirror-symmetry check
    ├── vla_server.py              # FastAPI + Cloudflare Tunnel GPU inference server
    ├── vla_remote_client.py       # 20 Hz thin client + live trajectory HUD renderer
    └── vla_inference.py           # Local 20 Hz closed-loop inference node
```
