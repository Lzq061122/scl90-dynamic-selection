r"""EXP-02A 第一步：固定题量回放（关闭早停），落缓存。

规范 2.7：各策略在 K = 5,10,15,20,30,40 完成测评，**不得只挑有利题量**。

做法
----
1. 每个策略在 `calib` 与 `val` 上各跑一次 `k_max = 40`（`BUDGET_MAX`），
   **不传 `stop_fn`**（= 关闭早停），概率轨迹每步都记录。
2. 各 K 的指标从同一条轨迹的**前缀**读取（`p[:, K]`）。这要求"选下一题"只依赖过去，
   所以先跑一次**前缀等价自检**（`--check-prefix`）：
   对每个策略分别用 `k_max=8` 与 `k_max=40` 跑同一批受测者，
   前 8 题的题号、分数、概率必须逐位相等。不相等就不允许用前缀代替独立重跑。
3. `calib` 的运行结果只用于**定校准器与阈值**（规范 2.6），`val` 才是报告分区。
4. `random` 用三个种子各跑一遍（题目排列不同），种子写进产物。

产物
----
`outputs/cache/ab/<policy>__<split>__s<seed>__k40.npz`（**不入库**，含逐人概率）
`outputs/a/a_run_manifest.json`（可入库：哈希、耗时、策略 provenance、自检结论）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\a_00_run.py
    python exp02_hidden_stratification\scripts\a_00_run.py --check-prefix
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import ab_common as AB  # noqa: E402
from exp02 import config as C  # noqa: E402

OUT_A = C.SUB_DIRS["a"]


def prefix_check(ctx: AB.Ctx, n: int = 200, k_small: int = 8, verbose: bool = True) -> dict:
    """前缀等价自检：k_max=8 与 k_max=40 的前 8 步必须逐位一致。"""
    e_ids = AB.E.SequentialEnv(ctx.ds, "val").sample_ids(n, seed=C.SPLIT_SEED + 11)
    rows = []
    ok_all = True
    for name in AB.POLICIES_A:
        seeds = AB.RANDOM_SEEDS[:1] if name == C.RANDOM else (C.SPLIT_SEED,)
        for seed in seeds:
            t0 = time.time()
            short, _ = AB.run_cell(ctx, "val", name, k_max=k_small, seed=seed, ids=e_ids)
            long, _ = AB.run_cell(ctx, "val", name, k_max=AB.K_MAX, seed=seed, ids=e_ids)
            same_items = bool(np.array_equal(short.items, long.items[:, :k_small]))
            same_ans = bool(np.array_equal(short.answers, long.answers[:, :k_small]))
            same_p = bool(np.allclose(short.p, long.p[:, : k_small + 1], equal_nan=True))
            ok = same_items and same_ans and same_p
            ok_all &= ok
            rows.append({"policy": name, "seed": int(seed),
                         "items_equal": same_items, "answers_equal": same_ans,
                         "p_equal": same_p, "ok": ok,
                         "seconds": round(time.time() - t0, 2)})
            if verbose:
                print(f"[prefix] {name:18s} items={same_items} answers={same_ans} p={same_p}")
    if not ok_all:
        raise AssertionError(f"前缀等价失败，禁止用前缀代替独立重跑：{rows}")
    return {"passed": True, "n": int(n), "k_small": int(k_small), "rows": rows,
            "note": "动态选题只依赖过去，k_max=40 的前 K 步与 k_max=K 的运行逐位相同，"
                    "因此各 K 的指标可以安全地从同一条 40 步轨迹上按前缀读取。"}


def run_all(ctx: AB.Ctx, verbose: bool = True) -> list[dict]:
    manifest: list[dict] = []
    for split in ("calib", "val"):
        for name in AB.POLICIES_A:
            seeds = AB.RANDOM_SEEDS if name == C.RANDOM else (C.SPLIT_SEED,)
            for seed in seeds:
                t0 = time.time()
                run, _ = AB.run_cell(ctx, split, name, k_max=AB.K_MAX, seed=seed)
                path = AB.save_run(run)
                st = ctx.strata.iloc[run.ids]
                manifest.append({
                    "policy": name,
                    "split": split,
                    "seed": int(seed),
                    "k_max": int(AB.K_MAX),
                    "n": int(run.n),
                    "positives": int(st["y"].sum()),
                    "seconds": round(time.time() - t0, 2),
                    "cache": path.name,
                    "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                    "route": "rule_informed" if name == C.RULE_AWARE_REF else "pure_data",
                    "stop_fn": None,
                })
                if verbose:
                    print(f"[run] {split:5s} {name:18s} s{seed} n={run.n} "
                          f"{time.time() - t0:.1f}s -> {path.name}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-02A 固定题量回放")
    ap.add_argument("--check-prefix", action="store_true", help="只跑前缀等价自检")
    ap.add_argument("--skip-prefix", action="store_true", help="跳过前缀自检（不推荐）")
    ap.add_argument("--n-draws", type=int, default=2)
    args = ap.parse_args()

    ctx = AB.build_ctx(with_hgb=False, n_draws=args.n_draws)
    OUT_A.mkdir(parents=True, exist_ok=True)

    prefix = None
    if not args.skip_prefix:
        prefix = prefix_check(ctx)
        AB.write_json(prefix, OUT_A / "a_prefix_check.json")
        if args.check_prefix:
            print("前缀等价自检通过；写 outputs/a/a_prefix_check.json")
            return 0

    manifest = run_all(ctx)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "spec": "RESEARCH_SPEC_ROUND2 §2.7（关闭早停，K=5/10/15/20/30/40）",
        "k_max": int(AB.K_MAX),
        "budgets": list(AB.BUDGETS),
        "code": {
            "env": "exp02.env.SequentialEnv + run_batch（stop_fn=None）",
            "probe": "exp02.probe.MaskedProbe（fit 分区训练；calib 只用于校准/阈值）",
            "policies": "exp02.policies（fixed_high_value / static_greedy 仅当训练集）",
        },
        "prefix_check": prefix,
        "data": {
            "split_seed": C.SPLIT_SEED,
            "views": ctx.meta["views"],
            "flip_distance_status": ctx.meta["flip_distance"]["status"],
            "flip_distance_coverage": ctx.meta["flip_distance"]["coverage"],
            "hard_positive_n_all": ctx.meta["hard_positive_n_all"],
            "hard_fd_threshold": ctx.meta["hard_fd_threshold"],
        },
        "runs": manifest,
        "notes": [
            "cache 目录不入库（.gitignore 的 outputs/cache/），因为含逐人概率轨迹。",
            "random 用三个固定种子；报告主行用种子 20261021，其余作敏感度。",
            "historical_rl 未列入：状态 not_comparable（见 outputs/x/historical_rl_status.json）。",
            "rule_aware_ref 属规则知情路线，单独报告，不并入纯数据驱动结论。",
        ],
    }
    AB.write_json(payload, OUT_A / "a_run_manifest.json")
    print(f"\n完成：{len(manifest)} 次回放；manifest -> outputs/a/a_run_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
