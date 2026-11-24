# -*- coding: utf-8 -*-
"""Lead 的测试集一次性确认（EXP-02）。

**约定**：`test` 分区在整个 EXP-02 中只被本脚本读一次。
运行前请确认 `outputs/lead/test_confirm.json` 不存在；若存在，脚本拒绝覆盖（除非 --force 并记录）。

用法
----
    $env:PYTHONPATH="exp02_hidden_stratification/src;exp01_intrinsic/src;exp01_revision/src"
    python exp02_hidden_stratification/scripts/lead_test_confirm.py                # 跑正式确认
    python exp02_hidden_stratification/scripts/lead_test_confirm.py --dry-run      # 只跑 val
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exp02_hidden_stratification" / "src"))
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))
sys.path.insert(0, str(REPO / "exp01_revision" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402

OUT = C.OUTPUT_DIR / "lead"
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "test_confirm.json"
CSV = OUT / "test_confirm.csv"

# 确认用的策略与预算（= 02A 的固定题量子集；不含早停，不含动态策略的额外随机性）
CONFIRM_POLICIES = (C.FIXED_HIGH_VALUE, C.STATIC_GREEDY)
CONFIRM_BUDGETS = (5, 10, 20, 40)
THRESHOLD = 0.5
GROUPS = C.PRIMARY_GROUPS            # G3/G5/G6/G7


def run_split(ds, probe, split: str) -> list[dict]:
    env = E.SequentialEnv(ds, split=split)
    ids = env.ids
    y = ds.y[ids]
    grp = ds.group_name[ids]
    rows = []
    for name in CONFIRM_POLICIES:
        pol = P.build(name, ds=ds)
        for k in CONFIRM_BUDGETS:
            res = E.run_batch(env, ids, pol, k_max=k, probe=probe,
                              threshold=THRESHOLD, meta={"split": split, "policy": name})
            p = np.asarray(res.p[:, k], dtype=float)
            m = V.binary_metrics(y, score=p, threshold=THRESHOLD)
            row = {
                "split": split, "policy": name, "budget": k,
                "n": int(ids.size), "n_pos": int(y.sum()),
                "auc": m.get("auc"), "recall": m.get("recall"), "specificity": m.get("specificity"),
                "balanced_acc": m.get("balanced_acc"),
                "brier": float(np.mean((p - y) ** 2)),
            }
            for g in GROUPS:
                sel = grp == g
                row[f"recall_{g}"] = float((p[sel] >= THRESHOLD).mean()) if sel.sum() else np.nan
                row[f"n_{g}"] = int(sel.sum())
            rows.append(row)
            print(f"  [{split}] {name:18s} k={k:2d} "
                  f"auc={row['auc']:.4f} rec={row['recall']:.4f} spec={row['specificity']:.4f} "
                  f"G3={row['recall_G3']:.3f}", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只在 val 上跑，不碰 test")
    ap.add_argument("--force", action="store_true", help="覆盖已有结果（会记录）")
    args = ap.parse_args()

    if RESULT.exists() and not args.force and not args.dry_run:
        print(f"[拒绝] {RESULT} 已存在。test 只允许读一次；确实需要重跑请加 --force。")
        return 2

    t0 = time.time()
    ds = D.get_dataset()
    probe = Q.MaskedProbe.fit(ds)
    print(f"[probe] fitted on fit 分区；flip_distance={D.flip_distance_status()['status']}")

    rows = run_split(ds, probe, C.REPORT_SPLIT)
    if not args.dry_run:
        rows += run_split(ds, probe, C.FINAL_SPLIT)

    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False, encoding="utf-8")

    # dry-run 不写 RESULT（否则会占用"test 只读一次"的名额）
    if args.dry_run:
        dry = OUT / "test_confirm_val_only.json"
        dry.write_text(json.dumps({"note": "dry-run：只在 val 上跑，test 未被读取",
                                   "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[dry-run done] {dry}  （test 未被读取；正式确认请去掉 --dry-run）")
        return 0

    # val vs test 差异
    gaps = []
    if not args.dry_run:
        for name in CONFIRM_POLICIES:
            for k in CONFIRM_BUDGETS:
                v = df[(df.split == C.REPORT_SPLIT) & (df.policy == name) & (df.budget == k)]
                t = df[(df.split == C.FINAL_SPLIT) & (df.policy == name) & (df.budget == k)]
                if len(v) and len(t):
                    gaps.append({
                        "policy": name, "budget": k,
                        "auc_val": float(v.auc.iloc[0]), "auc_test": float(t.auc.iloc[0]),
                        "delta_auc": float(t.auc.iloc[0] - v.auc.iloc[0]),
                        "recall_val": float(v.recall.iloc[0]), "recall_test": float(t.recall.iloc[0]),
                        "delta_recall": float(t.recall.iloc[0] - v.recall.iloc[0]),
                    })

    payload = {
        "note": "test 仅此一次读取；未用于任何调参、选阈值、选题序",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "split_sizes": {s: int((ds.split == s).sum()) for s in C.SPLIT_NAMES},
        "policies": list(CONFIRM_POLICIES), "budgets": list(CONFIRM_BUDGETS),
        "threshold": THRESHOLD,
        "rows": rows, "val_vs_test": gaps,
        "max_abs_delta_auc": max((abs(g["delta_auc"]) for g in gaps), default=None),
        "max_abs_delta_recall": max((abs(g["delta_recall"]) for g in gaps), default=None),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    RESULT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {RESULT}")
    if gaps:
        print(f"[val-vs-test] max |ΔAUC| = {payload['max_abs_delta_auc']:.4f}；"
              f"max |ΔRecall| = {payload['max_abs_delta_recall']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
