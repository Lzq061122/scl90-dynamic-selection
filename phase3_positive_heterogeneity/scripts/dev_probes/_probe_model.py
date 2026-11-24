"""临时探针：检视 Phase 2 冻结模型的字典结构。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO / "src"))


def main() -> None:
    import joblib

    obj = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")
    print(type(obj), list(obj.keys())[:20] if isinstance(obj, dict) else "")
    for k, v in (obj.items() if isinstance(obj, dict) else []):
        print(f"  {k}: {type(v)} {getattr(v, 'shape', '')}")
    clf = obj.get("clf") if isinstance(obj, dict) else None
    if clf is None and isinstance(obj, dict):
        for key in ("model", "estimator", "hgb"):
            if key in obj:
                clf = obj[key]
                print("using", key, type(clf))
    if clf is not None:
        Z = np.full((2, 90), np.nan)
        print("prior p:", clf.predict_proba(Z)[:, 1])


if __name__ == "__main__":
    main()
