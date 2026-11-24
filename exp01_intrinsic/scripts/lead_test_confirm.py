"""Lead 一次性测试集确认（规范第 0 节：test 只在汇总阶段读一次，不参与任何方法调整）。

做法
----
1. 用 train（10,060）拟合 EXP-01E 的主探针（logit，掩码训练），**不做任何调参**。
2. 题序 = train 单题 AUC 降序（与 EXP-01E 的 fixed_high_value 同口径，重新计算以自证）。
3. 在 val 与 test 上各评估一次 K=5/10/20/40 的 AUC / 平衡准确率 / Brier。
4. 报告 test 与 val 的差异（含聚类 bootstrap CI）与 test 的群体构成，
   用来判断"val 上的结论能否在 test 上复现"，而不是用来选方法。

运行：
    $env:PYTHONPATH="src"; python scripts/lead_test_confirm.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exp01 import config, data, stats  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
import exp01_probe as probe  # noqa: E402

BUDGETS = (5, 10, 20, 40)


def balanced_acc(p, y, thr=0.5):
    yh = (p >= thr).astype(int)
    sens = yh[y == 1].mean() if (y == 1).any() else np.nan
    spec = 1 - yh[y == 0].mean() if (y == 0).any() else np.nan
    return float((sens + spec) / 2)


def main() -> int:
    config.ensure_dirs()
    ds = data.get_dataset()
    tr, va, te = ds.idx("train"), ds.idx("val"), ds.idx("test")
    y = ds.y

    # train-only 高价值题序（单题 AUC 降序；方向统一为正）
    aucs = np.array([stats.auc_score(ds.X[tr, j], y[tr]) for j in range(ds.X.shape[1])])
    order0 = np.argsort(-aucs, kind="stable")
    top5 = [f"S{int(j)+1}" for j in order0[:5]]

    model = probe.fit_probe("logit", ds.X[tr], y[tr], config.SPLIT_SEED)

    rows = []
    for k in BUDGETS:
        for name, idx in (("val", va), ("test", te)):
            keep = probe.keep_prefix(order0, k, len(idx))
            Z = probe.build_state(ds.X[idx], keep)
            p = model.predict(Z)
            yy = y[idx]
            ci = stats.cluster_bootstrap_ci(
                ds.pattern_hash[idx],
                lambda ii, p=p, yy=yy: stats.auc_score(p[ii], yy[ii]),
                n_boot=1000, seed=config.BOOTSTRAP_SEED,
            )
            rows.append({
                "budget": k, "split": name, "n": int(len(idx)),
                "n_pos": int(yy.sum()),
                "auc": float(stats.auc_score(p, yy)),
                "auc_lo": ci["lo"], "auc_hi": ci["hi"],
                "balanced_acc": balanced_acc(p, yy),
                "brier": float(np.mean((p - yy) ** 2)),
            })

    # test 与 val 的同预算差异
    diffs = []
    for k in BUDGETS:
        a = next(r for r in rows if r["budget"] == k and r["split"] == "val")
        b = next(r for r in rows if r["budget"] == k and r["split"] == "test")
        diffs.append({"budget": k, "auc_val": a["auc"], "auc_test": b["auc"],
                      "delta_test_minus_val": b["auc"] - a["auc"]})

    groups = {g: int((ds.group_name[te] == g).sum()) for g in config.GROUP_NAMES}
    out = {
        "note": "test 仅此一次读取；未用于任何调参/选阈值/选题序",
        "train_n": int(len(tr)), "val_n": int(len(va)), "test_n": int(len(te)),
        "top5_high_value_items": top5,
        "items_by_train_auc": [f"S{int(j)+1}" for j in order0[:10]],
        "rows": rows,
        "val_vs_test": diffs,
        "test_group_counts": groups,
        "test_positive_rate": float(y[te].mean()),
        "val_positive_rate": float(y[va].mean()),
        "seed": config.SPLIT_SEED,
    }
    out_dir = config.OUTPUT_DIR / "lead"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_confirm.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
