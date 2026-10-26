"""为每个种子生成 40 步遮蔽轨迹与 train-only 题序。

缓存写入 outputs/_cache/seed_<seed>.npz，不进仓库。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

P22_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P22_ROOT / "src"))

from p22.config import CACHE_DIR, DATA_PATH, SEEDS  # noqa: E402


def run_one(seed: int, max_steps: int) -> tuple[int, float]:
    import numpy as np

    from p22.orders import build_orders
    from p22.protocol import outer_split
    from p22.trajectories import build_seed_trajectories, save_npz
    from scl90ml.data import compute_r0_labels, load_dataset, pattern_hash

    t0 = time.time()
    _, X, _ = load_dataset(DATA_PATH)
    y = compute_r0_labels(X)["y"]
    groups = pattern_hash(X)
    sp = outer_split(X, y, groups, seed)

    t1 = time.time()
    orders = build_orders(sp, seed)
    t2 = time.time()
    traj = build_seed_trajectories(sp, orders, seed, max_steps)
    t3 = time.time()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_npz(CACHE_DIR / f"seed_{seed}.npz", sp, orders, traj)
    return seed, time.time() - t0, {
        "orders": t2 - t1,
        "traj": t3 - t2,
        "n_tr": int(len(sp.tr)),
        "n_va": int(len(sp.va)),
        "n_te": int(len(sp.te)),
    }


def _parse_seeds(text: str) -> list[int]:
    if text == "all":
        return list(SEEDS)
    return [int(x) for x in text.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    seeds = _parse_seeds(args.seeds)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"data={DATA_PATH}", flush=True)
    print(f"seeds={seeds} steps={args.steps} workers={args.workers}", flush=True)

    if args.workers <= 1 or len(seeds) == 1:
        for s in seeds:
            out = run_one(s, args.steps)
            print(f"[seed {s}] elapsed={out[1]:.1f}s {out[2]}", flush=True)
        return

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, s, args.steps): s for s in seeds}
        for fut in as_completed(futs):
            seed, elapsed, info = fut.result()
            print(f"[seed {seed}] elapsed={elapsed:.1f}s {info}", flush=True)


if __name__ == "__main__":
    main()
