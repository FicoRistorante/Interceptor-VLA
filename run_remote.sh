#!/bin/bash
set -e

xhost +local:docker

COLAB_URL="$1"
SIM_SCRIPT="sim/start_multi_drone.sh"

if [ -z "$COLAB_URL" ]; then
    echo "Usage: ./run_remote.sh https://<your-tunnel-url>.trycloudflare.com"
    exit 1
fi

cleanup() {
    echo ""
    echo "[REMOTE] Stopping all containers..."
    docker compose --profile vla down --remove-orphans
}
trap cleanup EXIT INT TERM

# 1. Clean up stale containers & enforce real-time Gazebo execution
docker compose --profile vla down --remove-orphans
sed -i 's/<real_time_factor>[^<]*<\/real_time_factor>/<real_time_factor>1.0<\/real_time_factor>/g' "$SIM_SCRIPT"
echo "[REMOTE] Gazebo real_time_factor set to 1.0."

# 2. Launch Simulation, Rust Flight Core, and Target Drone in the background
echo "[REMOTE] Starting simulation, Rust flight core, and target drone..."
docker compose up -d sim flight-core target

# 3. Run the thin VLA client in the vla-inference container
echo "[REMOTE] Starting VLA thin client -> $COLAB_URL"
docker compose --profile vla run --rm -e VLA_SERVER_URL="$COLAB_URL" --no-deps vla-inference \
    bash -c "python3 /workspace/vla-training/vla_remote_client.py \"$COLAB_URL\""
