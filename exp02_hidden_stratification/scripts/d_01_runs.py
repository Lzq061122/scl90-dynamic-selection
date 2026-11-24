r"""EXP-02D 轨迹生成：主对照（从零到 K∈{5,10,15,20,30,40}）+ 视野对照（冻结前缀 + 追加）。

**一次跑满 40 题**（策略不含早停、不依赖预算），随后在同一轨迹上按 K 切片，
因此所有臂在每个 K 上的平均题量严格相同。

运行
----
    python exp02_hidden_stratification\scripts\d_01_runs.py            # 全部
    python exp02_hidden_stratification\scripts\d_01_runs.py --what main
    python exp02_hidden_stratification\scripts\d_01_runs.py --splits calib

轨迹写 `private/runs/`（不入库），聚合结果由 `d_02_report.py` 产生。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import d_harness as H  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import policies as P  # noqa: E402

K_MAX = max(C.BUDGETS_K)          # 40
PREFIXES = (10, 20)
PREFIX_ARMS = (C.FIXED_HIGH_VALUE, "one_step_gain", "plan2", "plan3")


def tau_plan_from_calib(ds, models, split_env, ids_cal) -> dict:
    """按预注册规则确定 τ_plan：calib 上 fixed_high_value 在 K=20 处满足 spec>=0.90 的最小阈值。"""
    pol = P.FixedHighValuePolicy.build(ds)
    tr = H.run_or_load(split_env, ids_cal, pol, 20, ap=models["ap"],
                       ap_hard=models["ap_hard"], split="calib")
    y = ds.y[tr["ids"]]
    p = tr["p"][:, 20]
    thr = H.threshold_at_specificity(y, p, 0.90)
    return {"tau_plan": float(thr["threshold"]), "spec_target": 0.90,
            "calib_spec_at_tau": float(thr["specificity"]),
            "calib_recall_at_tau": float(thr["recall"]),
            "reference_arm": C.FIXED_HIGH_VALUE, "reference_k": 20}


def main() -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--what", default="all", choices=["all", "main", "prefix"])
    ap_.add_argument("--splits", default="calib,val")
    ap_.add_argument("--force", action="store_true")
    args = ap_.parse_args()

    C.ensure_dirs()
    ds = D.get_dataset()
    t0 = time.time()
    models = H.build_models(ds)
    print(f"[info] 模型构造 {time.time() - t0:.1f}s  probe={models['probe_meta']}")

    # ---- 先按预注册规则定 τ_plan（只用 calib） ----
    # SequentialEnv 只接受 train/val/test；calib 走 train + view 过滤
    e_cal = E.SequentialEnv(ds, "train")
    ids_cal = e_cal.sample_ids(view="calib")
    print(f"[info] calib n={ids_cal.size}")
    tp = tau_plan_from_calib(ds, models, e_cal, ids_cal)
    out = C.SUB_DIRS["d"] / "_plan_params.json"
    out.write_text(json.dumps({**tp, "derived_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[info] τ_plan = {tp['tau_plan']:.4f}（{out.name}）")

    arms = H.arm_policies(models["ap"], models["ap_hard"], tau=tp["tau_plan"], ds=ds)
    e_val = E.SequentialEnv(ds, "val")
    envs = {
        "calib": (e_cal, ids_cal),
        "val": (e_val, e_val.sample_ids()),
    }
    name_by_arm = {k: (v.describe() if hasattr(v, "describe") else {"name": k})
                   for k, v in arms.items()}
    print(f"[info] 臂：{list(arms)}")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    log = []
    if args.what in ("all", "main"):
        for split in splits:
            env, ids = envs[split]
            for name, pol in arms.items():
                t1 = time.time()
                H.run_or_load(env, ids, pol, K_MAX, ap=models["ap"],
                              ap_hard=models["ap_hard"], split=split, force=args.force)
                dt = time.time() - t1
                log.append({"split": split, "arm": name, "steps": K_MAX, "seconds": round(dt, 1)})
                print(f"  [{split}] {name:18s} {K_MAX} 步  {dt:6.1f}s  "
                      f"({1000 * dt / K_MAX:.0f} ms/步)")

    if args.what in ("all", "prefix"):
        fhv = P.FixedHighValuePolicy.build(ds)
        prefix_orders = {b0: fhv.order()[:b0].tolist() for b0 in PREFIXES}
        for split in splits:
            env, ids = envs[split]
            for b0 in PREFIXES:
                for name in PREFIX_ARMS:
                    pol = arms[name]
                    t1 = time.time()
                    H.run_or_load(env, ids, pol, max(20, 20), ap=models["ap"],
                                  ap_hard=models["ap_hard"], split=split,
                                  prefix=prefix_orders[b0], force=args.force)
                    dt = time.time() - t1
                    log.append({"split": split, "arm": name, "prefix": b0,
                                "steps": 20, "seconds": round(dt, 1)})
                    print(f"  [{split}] prefix={b0:2d} {name:18s} 20 步  {dt:6.1f}s")

    (C.SUB_DIRS["d"] / "_run_log.json").write_text(
        json.dumps({"runs": log, "k_max": K_MAX, "prefixes": list(PREFIXES),
                    "prefix_arms": list(PREFIX_ARMS)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n完成，用时 {time.time() - t0:.1f}s；日志 outputs/d/_run_log.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
