"""让 `pytest` 从 tests/ 运行时也能导入 p21 与 Phase 1 的 scl90ml。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT.parent / "phase2_cost_sensitive" / "src", ROOT.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
