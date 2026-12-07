"""
Closed-loop flight benchmark logger for AeroFlow VLA-Interceptor.

Passively listens on dedicated telemetry mirror ports:
  - UDP 5566: Interceptor telemetry (from rust-flight-core)
  - UDP 5567: Target drone position (from target_drone.py)

Computes objective tracking KPIs during live Oracle or VLA flights:
  - Mean / median / min 3D & horizontal tracking distance (m)
  - Time-in-FOV percentage (%)
  - Mean absolute bearing error (deg)
  - Near-miss / collision count (< 1.0 m)
  - Optional JSON report export (`--out eval/vla_benchmark.json`)

Usage:
    python3 eval/closed_loop_metrics.py --label vla_v3 --duration 60 --out eval/vla_v3.json
"""

import argparse
import json
import math
import os
import socket
import time

INT_EVAL_PORT = 5566
TGT_EVAL_PORT = 5567
HFOV_HALF_RAD = math.radians(30.0)
VFOV_HALF_RAD = math.radians(22.5)
COLLISION_RADIUS_M = 1.0


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def drain_latest(sock: socket.socket) -> dict | None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop tracking metrics logger")
    parser.add_argument("--label", default="vla", help="Run label (e.g. oracle, vla_v3)")
    parser.add_argument("--duration", type=float, default=60.0, help="Logging duration in seconds (0 = until Ctrl+C)")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()

    int_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    int_sock.bind(("0.0.0.0", INT_EVAL_PORT))
    int_sock.setblocking(False)

    tgt_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tgt_sock.bind(("0.0.0.0", TGT_EVAL_PORT))
    tgt_sock.setblocking(False)

    int_state: dict | None = None
    tgt_pos: dict | None = None
    dists_3d: list[float] = []
    dists_xy: list[float] = []
    yaw_errs_deg: list[float] = []
    in_fov_flags: list[bool] = []
    collisions = 0
    in_collision = False

    print(f"[BENCH] Waiting for telemetry on UDP {INT_EVAL_PORT}/{TGT_EVAL_PORT} (label={args.label})...")
    start_t: float | None = None
    last_print_t = 0.0

    try:
        while True:
            now = time.monotonic()
            li = drain_latest(int_sock)
            lt = drain_latest(tgt_sock)
            if li is not None:
                int_state = li
            if lt is not None:
                tgt_pos = lt

            # Wait until both drones are airborne (> 6 m) before starting benchmark timer
            if int_state is None or tgt_pos is None or int_state["z"] > -6.0:
                time.sleep(0.05)
                continue

            if start_t is None:
                start_t = now
                print(f"[BENCH] Both drones airborne -> recording metrics for {args.duration:.0f}s...")

            elapsed = now - start_t
            if args.duration > 0 and elapsed >= args.duration:
                break

            dx = tgt_pos["x"] - int_state["x"]
            dy = tgt_pos["y"] - int_state["y"]
            dz = tgt_pos["z"] - int_state["z"]
            d_xy = math.hypot(dx, dy)
            d_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

            bearing = math.atan2(dy, dx)
            rel_yaw = abs(wrap_angle(bearing - int_state["yaw"]))
            elev = math.atan2(-dz, max(d_xy, 1e-3))
            rel_pitch = abs(elev - int_state["pitch"])
            in_fov = (d_xy < 1.0) or (rel_yaw <= HFOV_HALF_RAD and rel_pitch <= VFOV_HALF_RAD)

            dists_3d.append(d_3d)
            dists_xy.append(d_xy)
            yaw_errs_deg.append(math.degrees(rel_yaw))
            in_fov_flags.append(in_fov)

            if d_3d < COLLISION_RADIUS_M:
                if not in_collision:
                    collisions += 1
                    in_collision = True
            else:
                in_collision = False

            if (now - last_print_t) >= 2.0:
                last_print_t = now
                fov_pct = 100.0 * sum(in_fov_flags) / len(in_fov_flags)
                print(
                    f"[BENCH] t={elapsed:5.1f}s | Dist={d_3d:4.1f}m | "
                    f"YawErr={math.degrees(rel_yaw):4.1f} deg | InFOV={fov_pct:5.1f}%"
                )

            time.sleep(0.1)  # 10 Hz sampling
    except KeyboardInterrupt:
        print("\n[BENCH] Stopped by user.")
    finally:
        int_sock.close()
        tgt_sock.close()

    if not dists_3d:
        print("[BENCH] No airborne samples recorded.")
        return

    dists_sorted = sorted(dists_3d)
    median_3d = dists_sorted[len(dists_sorted) // 2]
    summary = {
        "label": args.label,
        "samples": len(dists_3d),
        "duration_sec": round((time.monotonic() - start_t) if start_t else 0.0, 1),
        "mean_dist_3d_m": round(sum(dists_3d) / len(dists_3d), 2),
        "median_dist_3d_m": round(median_3d, 2),
        "min_dist_3d_m": round(min(dists_3d), 2),
        "mean_dist_xy_m": round(sum(dists_xy) / len(dists_xy), 2),
        "mean_yaw_err_deg": round(sum(yaw_errs_deg) / len(yaw_errs_deg), 2),
        "time_in_fov_pct": round(100.0 * sum(in_fov_flags) / len(in_fov_flags), 1),
        "collisions_under_1m": collisions,
    }

    print("\n================= CLOSED-LOOP BENCHMARK =================")
    for k, v in summary.items():
        print(f"  {k:22s}: {v}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[BENCH] Saved report -> {args.out}")


if __name__ == "__main__":
    main()
