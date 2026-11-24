"""R5 / R7 一键复跑（干净进程、固定种子）。

    cd exp01_revision/scripts
    $env:PYTHONIOENCODING="utf-8"
    python run_all_r57.py

顺序：r5_pair_reanalysis → r5_mi_explanations → r7_audit。
全部为**只读**原版 `exp01_intrinsic/`，产物只写 `exp01_revision/outputs/{r5,r7,figures}`。
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ("r5_pair_reanalysis.py", "r5_mi_explanations.py", "r5_supplement.py",
         "r7_fusion_surface.py", "r7_audit.py")


def main() -> int:
    rc_all = 0
    for s in STEPS:
        t = time.time()
        print(f"\n{'=' * 78}\n>>> {s}\n{'=' * 78}", flush=True)
        rc = subprocess.call([sys.executable, str(HERE / s)], cwd=str(HERE))
        print(f"<<< {s}  exit={rc}  {time.time() - t:.1f}s", flush=True)
        rc_all = rc_all or rc
    return rc_all


if __name__ == "__main__":
    raise SystemExit(main())
