"""Cohort roles, rule components and a prefix-only replay interface."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "results"
PRIVATE = HERE / "private"
SEED = 20261208
for sub in ("exp01_intrinsic/src", "exp02_hidden_stratification/src", "phase3_positive_heterogeneity/src"):
    sys.path.insert(0, str(REPO / sub))
default_csv = REPO.parent / "个人研究" / "scl90" / "phase1_audit" / "outputs" / "analysis_ready.csv"
if default_csv.exists():
    os.environ.setdefault("SCL90_ANALYSIS_READY", str(default_csv))
from exp01.config import ANALYSIS_READY, ANALYSIS_READY_SHA256
from exp01.data import get_dataset, MAIN_FACTORS, FACTOR_ITEMS
from exp02.data import _two_way_group_split
from exp02.probe import MaskedProbe

LEVELS = np.array([2, 3, 4, 5, 6, 8, 10, 12, 13, 16, 20, 25, 30, 40, 50, 60, 70, 80, 90])
MAPPING = np.zeros((90, 11), dtype=np.float32)
MAPPING[:, :2] = 1
for i, factor in enumerate(MAIN_FACTORS, start=2):
    MAPPING[np.array(FACTOR_ITEMS[factor]) - 1, i] = 1
CUT = np.r_[70, 44, MAPPING[:, 2:].sum(0)].astype(np.float32)
MAXIMA = np.array([4, 1] + [4] * 9, dtype=np.float32)
FROZEN_ORDER = HERE / "reference" / "static_greedy.json"
OLD_WORK = REPO / "exp02_hidden_stratification/outputs/e/_workpoints_frozen.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_order():
    obj = json.loads(FROZEN_ORDER.read_text(encoding="utf-8-sig"))
    front = [int(j) - 1 for j in obj["order"]]
    assert len(front) == len(set(front)) == 40 and obj["n_train"] == 10060
    return np.array(front + [j for j in range(90) if j not in front])


def components(observed, items):
    """Partial lower sums computable from exactly the columns delivered by the environment."""
    if observed.ndim != 2 or observed.shape[1] != len(items) or len(set(items)) != len(items):
        raise ValueError("prefix columns and question IDs must align and be unique")
    lower = observed.astype(np.float32) @ MAPPING[items]
    lower[:, 1] = (observed > 0).sum(axis=1)
    missing = MAPPING.sum(axis=0) - MAPPING[items].sum(axis=0)
    upper = lower + missing * MAXIMA
    return lower, upper, missing


def certified(lower, upper):
    return (lower >= CUT).any(1), (upper < CUT).all(1)


def exact_distance(x):
    """Minimum integer score edits to flip the OR rule, using disjoint factor capacities."""
    lo, _, _ = components(x, np.arange(90))
    neg_distance = (CUT - lo).min(1)
    main = MAPPING[:, 2:].astype(bool)
    if np.any(main.sum(1) > 1):
        raise ValueError("capacity argument requires disjoint scoring factors")
    gains = []
    for ids in [np.where(col)[0] for col in main.T] + [np.where(~main.any(1))[0]]:
        sorted_scores = np.sort(x[:,ids],axis=1)[:,::-1]
        cap = len(ids)-1 if main[ids].any() else 4*len(ids)
        best = np.minimum(cap,np.cumsum(sorted_scores,axis=1))
        gains.append(np.diff(best,axis=1,prepend=0))
    # Each group's marginal gains are non-increasing; a tie can always be taken prefix first.
    all_gains = np.sort(np.column_stack(gains),axis=1)[:,::-1]
    max_kept = np.minimum(CUT[0]-1,all_gains[:,:int(CUT[1])-1].sum(1))
    return np.where((lo>=CUT).any(1),lo[:,0]-max_kept,neg_distance).astype(int)


def expose(x, order, k):
    return np.ascontiguousarray(x[:, order[:k]])


@dataclass
class Rows:
    x: np.ndarray
    y: np.ndarray
    cond: np.ndarray
    near: np.ndarray
    distance: np.ndarray
    group: np.ndarray
    pattern: np.ndarray
    gender: np.ndarray
    role: str


def load_roles(names):
    """Only explicitly requested partitions are returned to a stage. No historical cache writes."""
    source = get_dataset(cache=False)
    train = np.where(source.split == "train")[0]
    roles = source.split.astype(object).copy()
    roles[train] = _two_way_group_split(source.pattern_hash[train], .30, 20261022)
    old_cal = np.where(roles == "calib")[0]
    value = _two_way_group_split(source.pattern_hash[old_cal], .50, SEED)
    roles[old_cal] = np.where(value == "fit", "value", "risk")
    if pd.DataFrame({"pattern": source.pattern_hash, "role": roles}).groupby("pattern").role.nunique().max() != 1:
        raise ValueError("cross-partition pattern")
    detail = Path(os.environ.get("EXP02_FLIP_DISTANCE_CSV", REPO / "exp01_revision/outputs/r6/_detail/flip_distance.csv"))
    frame = None
    if detail.exists():
        frame = pd.read_csv(detail, usecols=["record_id", "pattern_hash", "flip_distance", "y"])
        if not frame.record_id.is_unique or len(frame) != len(source):
            raise ValueError("invalid R6 join")
        frame = frame.set_index("record_id").loc[source.record_id]
    gender = pd.read_csv(ANALYSIS_READY, usecols=["gender"]).gender.fillna("missing").astype(str).to_numpy()
    out = {}
    for name in names:
        ids = np.where(roles == name)[0]
        x, y = source.X[ids], source.y[ids].astype(bool)
        fd = exact_distance(x)
        if frame is not None:
            rows = frame.iloc[ids]
            if (not np.array_equal(rows.pattern_hash.astype(str),source.pattern_hash[ids].astype(str))
                    or not np.array_equal(rows.y,y) or not np.array_equal(rows.flip_distance,fd)):
                raise ValueError("exact capacities disagree with the historical R6 evidence")
        lower, upper, _ = components(x, np.arange(90))
        cond = lower >= CUT
        assert np.array_equal(lower, upper) and np.array_equal(y, cond.any(1))
        group = source.group_code[ids]
        near = y & np.isin(group, [3, 5, 6, 7]) & (fd <= 4)
        out[name] = Rows(x, y, cond, near, fd, group, source.pattern_hash[ids], gender[ids], name)
    return out


def legacy_model(fit):
    from types import SimpleNamespace
    stub = SimpleNamespace(X=fit.x, y=fit.y, split=np.repeat("train", len(fit.y)))
    probe = MaskedProbe.fit(stub, np.arange(len(fit.y)), seed=20261021, n_draws=2, with_tables=False)
    return probe.model


def cohort_summary(samples):
    return [{"split": key, "records": len(r.y), "patterns": len(np.unique(r.pattern)),
             "positive": int(r.y.sum()), "negative": int((~r.y).sum()),
             "boundary": int(r.near.sum()), "zero_forms": int((r.x.sum(1) == 0).sum())}
            for key, r in samples.items()]

