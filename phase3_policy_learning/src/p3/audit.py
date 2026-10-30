"""只读数据审计。

不做任何修改，只把"这份数据能不能用来跑 Phase3"变成一份可复核的 JSON：
表结构、值域、R0 双实现对拍、重复组、划分摘要、文件指纹。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scl90ml.config import sha256_file
from scl90ml.data import compute_r0_labels

from .constants import ITEM_COLS, SPLIT_SEED
from .scoring import r0_labels
from .split import build_splits, pattern_group_ids


def _python(value):
    if isinstance(value, dict):
        return {str(k): _python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_python(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return _python(value.tolist())
    return value


def _cell_matrix(frame) -> np.ndarray:
    return frame[list(ITEM_COLS)].to_numpy(dtype=np.int64, copy=False)


def audit_frame(frame, *, seed: int = SPLIT_SEED) -> dict:
    """对已读入的 DataFrame 做审计，不写任何文件。"""
    columns = list(frame.columns)
    missing = [c for c in ITEM_COLS if c not in columns]
    hard_failures: list[str] = []

    report: dict = {
        "n_rows": int(len(frame)),
        "n_columns": int(len(columns)),
        "n_items": int(len(ITEM_COLS) - len(missing)),
        "missing_columns": missing,
        "item_out_of_range_rows": 0,
        "hard_failures": hard_failures,
        "r0": {},
        "duplicates": {},
        "split": {},
    }

    if missing:
        hard_failures.append(f"missing item columns: {','.join(missing)}")
        return report

    X = _cell_matrix(frame)
    bad = np.any((X < 0) | (X > 4), axis=1)
    report["item_out_of_range_rows"] = int(bad.sum())
    if bad.any():
        hard_failures.append(f"{int(bad.sum())} rows contain item values outside 0-4")
        # 后续统计在裁剪后的副本上继续，保证报告仍能给出结构信息
        X = np.clip(X, 0, 4)
    report["r0_computed_after_clipping"] = bool(bad.any())

    y = r0_labels(X)
    reference = compute_r0_labels(X)["y"]
    mismatch = int(np.sum(y != reference))
    n_pos = int(y.sum())
    report["r0"] = {
        "n_pos": n_pos,
        "n_neg": int(len(y) - n_pos),
        "prevalence": float(n_pos / len(y)) if len(y) else 0.0,
        "mismatch_vs_reference": mismatch,
    }
    if mismatch:
        hard_failures.append(f"R0 label mismatch against scl90ml: {mismatch} rows")

    groups = pattern_group_ids(X)
    unique_patterns = int(len(np.unique(groups)))
    report["duplicates"] = {
        "n_unique_patterns": unique_patterns,
        "n_duplicate_records": int(len(groups) - unique_patterns),
        "n_groups": unique_patterns,
    }

    try:
        splits = build_splits(X, y, seed=seed)
    except ValueError as exc:
        hard_failures.append(f"split failed: {exc}")
        return report

    for name in ("fit", "inner_val", "outer_val", "outer_test"):
        block = getattr(splits, name)
        block_labels = y[block]
        report["split"][name] = {
            "n_rows": int(len(block)),
            "prevalence": float(block_labels.mean()) if len(block) else 0.0,
        }
    return report


def audit_file(path, *, expect_sha256: str | None = None, seed: int = SPLIT_SEED) -> dict:
    """读 CSV 并审计；`expect_sha256` 不符时记入 hard_failures。"""
    import pandas as pd

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"data file not found: {target}")

    digest = sha256_file(target)
    frame = pd.read_csv(target, encoding="utf-8-sig")
    report = audit_frame(frame, seed=seed)
    report["data_path"] = str(target)
    report["data_sha256"] = digest
    report["file_bytes"] = int(target.stat().st_size)
    report["source_row_index_present"] = "source_row_index" in frame.columns

    if expect_sha256 is not None and digest.lower() != expect_sha256.lower():
        report["hard_failures"].append(
            f"sha256 mismatch: expected {expect_sha256.lower()}, got {digest.lower()}"
        )
    return _python(report)


def write_json(payload, path) -> None:
    target = Path(path)
    if target.suffix == "":
        target = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_python(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


__all__ = ["audit_file", "audit_frame", "write_json"]
