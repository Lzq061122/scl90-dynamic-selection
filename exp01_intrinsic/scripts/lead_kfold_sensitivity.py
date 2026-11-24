"""Lead 敏感性抽检：EXP-01D 的 ΔAUC 在"记录级 KFold"与"按 pattern_hash 分组的 GroupKFold"下的差异。

只做一件事：对 d_pool_spec.json 的候选池（196 对）与随机对照（20 对），用统一口径
（train 上 5 折、单题与双题同为 one-hot + L2 逻辑回归 C=1.0）计算
ΔAUC = AUC(双题) − max(AUC(单题))，比较两种分折方式的分布。
用于回答"按重复模式分组后，组合增量是否仍然存在、量级变化多少"。

运行：$env:PYTHONPATH="src"; python scripts/lead_kfold_sensitivity.py
输出：outputs/lead/kfold_sensitivity.json / .csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exp01 import config, data, stats  # noqa: E402

C = 1.0
N_SPLITS = 5


def onehot(cols: np.ndarray) -> np.ndarray:
    n, k = cols.shape
    out = np.zeros((n, k * 5), dtype=np.float32)
    rows = np.arange(n)[:, None]
    out[rows, np.arange(k)[None, :] * 5 + cols] = 1.0
    return out


def cv_auc(X, y, groups, grouped: bool, seed: int = 0) -> float:
    if grouped:
        it = GroupKFold(n_splits=N_SPLITS).split(X, y, groups)
    else:
        it = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed).split(X)
    p = np.zeros(len(y))
    for tr, te in it:
        clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return stats.auc_score(p, y)


def parse(tag: str) -> tuple[int, int]:
    a, b = tag.split("-")
    return int(a[1:]) - 1, int(b[1:]) - 1


def main() -> int:
    config.ensure_dirs()
    ds = data.get_dataset()
    tr = ds.idx("train")
    X5 = ds.X[tr].astype(np.int64)
    y = ds.y[tr]
    groups = ds.pattern_hash[tr]

    spec = json.loads((config.SUB_DIRS["d"] / "d_pool_spec.json").read_text(encoding="utf-8"))
    pool = [parse(t) for t in spec["pool_pairs"]]
    controls = [parse(t) for t in spec["control_pairs"]]
    control_set = set(controls)

    singles = {}
    for j in sorted({i for pair in pool + controls for i in pair}):
        Xj = onehot(X5[:, [j]])
        singles[j] = {g: cv_auc(Xj, y, groups, g) for g in (False, True)}

    rows = []
    for a, b in pool + controls:
        Xab = onehot(X5[:, [a, b]])
        for grouped in (False, True):
            joint = cv_auc(Xab, y, groups, grouped)
            base = max(singles[a][grouped], singles[b][grouped])
            rows.append({
                "item_j": a + 1, "item_k": b + 1, "grouped": grouped,
                "is_control": (a, b) in control_set,
                "auc_joint": joint, "auc_best_single": base,
                "delta_auc": joint - base,
            })

    df = pd.DataFrame(rows)
    summ: dict[str, dict] = {}
    for grouped, g in df.groupby("grouped"):
        key = "group_kfold" if grouped else "record_kfold"
        for scope, sub in (("pool", g[~g["is_control"]]), ("control", g[g["is_control"]])):
            summ[f"{key}_{scope}"] = {
                "n_pairs": int(len(sub)),
                "delta_median": float(sub["delta_auc"].median()),
                "delta_mean": float(sub["delta_auc"].mean()),
                "delta_max": float(sub["delta_auc"].max()),
                "delta_min": float(sub["delta_auc"].min()),
                "share_positive": float((sub["delta_auc"] > 0).mean()),
            }

    out = {
        "note": "Lead 独立敏感性抽检：同一候选池、同一模型口径，仅改变分折方式",
        "n_train": int(len(tr)),
        "n_clusters": int(len(np.unique(groups))),
        "C": C, "n_splits": N_SPLITS,
        "summary": summ,
    }
    lead = config.OUTPUT_DIR / "lead"
    lead.mkdir(parents=True, exist_ok=True)
    (lead / "kfold_sensitivity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(lead / "kfold_sensitivity.csv", index=False)
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
