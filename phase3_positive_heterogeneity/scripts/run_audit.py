"""仓库与数据只读审计（C0 前置）。

产出 `outputs/audit_data.json`：
- 数据指纹、行数、取值域；
- R0 分量与互斥分组覆盖校验；
- 冻结划分复现结果（与历史 split_summary / errors_phase2.csv 对拍）；
- 分组可达性见证自校验。

只读：不写回任何原始数据或历史产物。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, frozen_split, split_summary, split_indices  # noqa: E402
from p3c import groups as G  # noqa: E402


def main() -> None:
    C.ensure_dirs()
    ds = load_dataset()
    rep: dict = {
        "analysis_ready": str(C.ANALYSIS_READY),
        "analysis_ready_sha256": ds.sha256,
        "sha_matches_frozen": bool(ds.sha256 == C.ANALYSIS_READY_SHA256),
        "n_rows": int(len(ds)),
        "n_items": int(ds.X.shape[1]),
        "item_min": int(ds.X.min()),
        "item_max": int(ds.X.max()),
        "n_positive_R0": int(ds.y.sum()),
        "positive_rate": float(ds.y.mean()),
        "n_unique_patterns": int(pd.Series(ds.frame["pattern_hash"]).nunique()),
        "n_all_zero": int(ds.frame["all_zero"].sum()),
    }

    part = G.verify_partition(ds.group, ds.y)
    rep["partition"] = part

    dist = G.group_distribution(ds.group, ds.y)
    dist.to_csv(C.OUTPUT_DIR / "group_distribution_raw.csv", index=False, encoding="utf-8-sig")
    rep["group_counts"] = {row["group"]: int(row["n"]) for _, row in dist.iterrows()}

    reach = G.reachability_analysis()
    rep["reachability_all_witnesses_verified"] = bool(reach["logically_reachable"].all())

    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    summ = split_summary(ds.frame, split)
    rep["split_summary"] = summ.to_dict(orient="records")
    rep["split_seed"] = C.SPLIT_SEED
    rep["groups_with_shared_pattern_across_splits"] = int(
        ds.frame.assign(split=split)
        .groupby("pattern_hash")["split"]
        .nunique()
        .gt(1)
        .sum()
    )

    # 与历史划分汇总对拍
    hist_ok = {}
    if C.HIST_SPLIT_SUMMARY.exists():
        hist = pd.read_csv(C.HIST_SPLIT_SUMMARY)
        merged = summ.merge(hist, on="split", suffixes=("", "_hist"))
        hist_ok["split_summary_match"] = bool(
            np.array_equal(
                merged["n_records"].to_numpy(), merged["n_records_hist"].to_numpy()
            )
            and np.array_equal(
                merged["n_positive"].to_numpy(), merged["n_positive_hist"].to_numpy()
            )
        )
        hist_ok["hist_summary"] = hist.to_dict(orient="records")
    if C.HIST_ERROR_FILE.exists():
        hist_err = pd.read_csv(C.HIST_ERROR_FILE)
        idx = split_indices(split)["test"]
        my_ids = set(ds.frame["record_id"].to_numpy()[idx].tolist())
        hist_ids = set(hist_err["record_id"].tolist())
        hist_ok["test_set_exact_match_errors_phase2"] = bool(my_ids == hist_ids)
        hist_ok["n_test_mine"] = len(my_ids)
        hist_ok["n_test_hist"] = len(hist_ids)
    rep["historical_split_reproduction"] = hist_ok

    with open(C.OUTPUT_DIR / "audit_data.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)

    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
