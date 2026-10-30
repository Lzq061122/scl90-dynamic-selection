import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT.parent

for extra in (
    ROOT / "src",
    REPO / "src",
    REPO / "phase2_1_stop_audit" / "src",
    REPO / "phase2_cost_sensitive" / "src",
    REPO / "phase2_2_fair_baseline" / "src",
):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
