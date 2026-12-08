"""Shared protocol constants and development-only data entry point."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "exp03_boundary"
sys.path.insert(0, str(PRIOR))
from cohort import (ANALYSIS_READY_SHA256, CUT, MAPPING, MAXIMA, MAIN_FACTORS,
                    cohort_summary, load_roles, sha, write_json)
from evaluation import METRICS, lower_lookup, metrics

RESULTS = HERE / "results"
MODELS = HERE / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
SEED = 31027
STEPS = np.array([2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 38, 46, 56, 68, 80, 90])
TARGETS = {"primary": (.95, .90, .90), "strict": (.97, .95, .90)}


def data(*roles):
    if set(roles) - {"fit", "risk", "value", "val"}:
        raise ValueError("Only development roles are available in this study")
    return load_roles(roles)


def save_table(name, rows):
    pd.DataFrame(rows).to_csv(RESULTS / (name + ".csv"), index=False, float_format="%.9g")

