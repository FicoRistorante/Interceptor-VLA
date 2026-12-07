#!/bin/bash

xhost +local:docker

set -e

MODE="$1"
DATASET_NAME="${DATASET_NAME:-episode_002}"
SIM_SCRIPT="sim/start_multi_drone.sh"

set_rtf() {
    local rtf="$1"
    sed -i "s/<real_time_factor>[^<]*<\/real_time_factor>/<real_time_factor>${rtf}<\/real_time_factor>/g" "$SIM_SCRIPT"
    echo "[PIPELINE] Gazebo real_time_factor set to ${rtf}."
}

cleanup() {
    echo "[PIPELINE] Stopping running containers..."
    docker compose --profile vla down --remove-orphans
}

case "$MODE" in
  collect)
    cleanup
    set_rtf "1.0"
    echo "[PIPELINE] Clearing previous dataset (data-gen/${DATASET_NAME})..."
    rm -rf "data-gen/${DATASET_NAME}"
    echo "[PIPELINE] Starting data collection (auto-stops at MAX_FRAMES or on Ctrl+C)..."
    DATASET_DIR="/workspace/data-gen/${DATASET_NAME}" \
      docker compose up --abort-on-container-exit --exit-code-from oracle sim flight-core target oracle || true
    cleanup
    echo "[PIPELINE] Packaging dataset archive for Colab..."
    (cd data-gen && zip -q -r "../vla-training/${DATASET_NAME}.zip" "${DATASET_NAME}")
    echo "[PIPELINE] Done! Archive saved to: vla-training/${DATASET_NAME}.zip"
    ;;

  infer)
    if [ ! -f "vla-training/checkpoints/flow_vla_v3/action_head.pt" ]; then
        echo "[ERROR] No checkpoint found at vla-training/checkpoints/flow_vla_v3/!"
        exit 1
    fi
    cleanup
    set_rtf "1.0"
    echo "[PIPELINE] Starting local closed-loop VLA inference (RTF=1.0)..."
    docker compose --profile vla up sim flight-core target vla-inference
    ;;

  pack)
    (cd data-gen && zip -q -r "../vla-training/${DATASET_NAME}.zip" "${DATASET_NAME}")
    echo "[PIPELINE] Archive updated: vla-training/${DATASET_NAME}.zip"
    ;;

  stop)
    cleanup
    ;;

  *)
    echo "Usage: ./run_pipeline.sh {collect|infer|pack|stop}"
    echo "  collect : Collects a new episode with the Lead-Pursuit Oracle and zips it for Colab"
    echo "  infer   : Starts local closed-loop VLA inference"
    echo "  pack    : Re-packs data-gen/\${DATASET_NAME} into vla-training/\${DATASET_NAME}.zip"
    echo "  stop    : Stops all containers including the VLA profile"
    exit 1
    ;;
esac
