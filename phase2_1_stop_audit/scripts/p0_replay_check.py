"""P0 真实回放校验：离线轨迹 + apply_stop 是否与逐步 AnswerGuard 回放一致。

两个配置：

* ``selected``：Phase 2 在主划分上实际选中的停止参数（thr 落在 (lo, hi) 内）。
* ``adversarial``：``thr > hi``，用于暴露 Phase 2 统一 thr 判标签与逐步回放的分歧。

回放严格经 ``AnswerGuard``，策略只能看到已答题目。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from p21.config import OUTPUT_DIR, PHASE2_OUTPUT, SEEDS, ensure_dirs  # noqa: E402
from p21.stop_semantics import REASON_BUDGET, StopRule, apply_stop, apply_stop_legacy  # noqa: E402

from p2.labels import compute_label_versions  # noqa: E402
from p2.question_selector import ExpectedInfoGainSelector  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.replay import AnswerGuard  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402


def replay_one(model, selector, values, rule: StopRule, item_limit: int) -> tuple[int, int, int]:
    guard = AnswerGuard(np.asarray(values))
    answers: dict[int, int] = {}
    while len(answers) < item_limit:
        p = float(model.predict_state(answers))
        action, pred, reason = rule.decide(p, len(answers))
        if action == "STOP":
            return int(pred), len(answers), int(reason)
        best, _ = selector.score(model, answers, p)
        if best is None:
            break
        idx = int(best)
        answers[idx] = guard.ask(idx)
    p = float(model.predict_state(answers))
    return int(p >= rule.thr), len(answers), int(REASON_BUDGET)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    args = ap.parse_args()
    ensure_dirs()

    df, X, labels = load_dataset()
    labels = compute_label_versions(X)
    y0 = labels["R0"]
    seed = SEEDS[0]
    names = stratified_group_split(y0, df["pattern_hash"].to_numpy(), seed=seed)
    te = np.where(names == "test")[0]
    ps = np.load(PHASE2_OUTPUT / f"traj_cache_{seed}.npz")["PS_te"]
    y_te = y0[te]

    blob = joblib.load(PHASE2_OUTPUT / "phase2_model.joblib")
    model, tables = blob["model"], blob["tables"]
    selector = ExpectedInfoGainSelector(tables)

    replay_cfg = pd.read_csv(OUTPUT_DIR / "p0_selection_replay.csv")
    sel = replay_cfg[
        (replay_cfg.seed == seed)
        & (replay_cfg.grid == "evaluate_default")
        & (replay_cfg.target == 0.90)
    ].iloc[0]
    cfg = json.loads(sel["legacy_cfg"])
    configs = {
        "selected": StopRule(
            "S3", int(cfg["max_items"]), hi=cfg["hi"], lo=cfg["lo"], thr=cfg["thr"]
        ),
        "adversarial": StopRule("S3", 20, hi=0.55, lo=0.05, thr=0.70),
    }
    print(f"[cfg selected] {cfg}")

    rows = []
    n = min(args.n, len(te))
    for name, rule in configs.items():
        cost_v, pred_v, reason_v = apply_stop(ps, rule)
        cost_l, pred_l = apply_stop_legacy(
            ps, hi=rule.hi, lo=rule.lo, thr=rule.thr, max_items=rule.max_items
        )
        for i in range(n):
            rp, rc, rr = replay_one(model, selector, X[te[i]], rule, rule.max_items)
            rows.append(
                {
                    "config": name,
                    "i": i,
                    "y": int(y_te[i]),
                    "offline_cost": int(cost_v[i]),
                    "offline_pred_v2": int(pred_v[i]),
                    "offline_pred_legacy": int(pred_l[i]),
                    "replay_cost": rc,
                    "replay_pred": rp,
                    "replay_reason": rr,
                }
            )
        sub = pd.DataFrame([r for r in rows if r["config"] == name])
        print(
            f"[{name}] n={n} cost_agree={float((sub.offline_cost == sub.replay_cost).mean()):.4f} "
            f"v2_agree={float((sub.offline_pred_v2 == sub.replay_pred).mean()):.4f} "
            f"legacy_agree={float((sub.offline_pred_legacy == sub.replay_pred).mean()):.4f}",
            flush=True,
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "p0_replay_check.csv", index=False, encoding="utf-8-sig")
    summary = (
        out.groupby("config")
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "cost_agree": float((g.offline_cost == g.replay_cost).mean()),
                    "v2_agree": float((g.offline_pred_v2 == g.replay_pred).mean()),
                    "legacy_agree": float((g.offline_pred_legacy == g.replay_pred).mean()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "p0_replay_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
