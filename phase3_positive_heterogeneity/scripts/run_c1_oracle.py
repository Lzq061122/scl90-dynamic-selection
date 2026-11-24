"""C1-4 补充诊断：提前判阴后的“继续提问”上界与信息获取路径。

回答两个问题：
1. 被提前判阴的 S1 阳性，在**同一 EIG 策略**下继续提问，能否在 ≤10 题内纠正？
2. 若允许“Oracle 优先补问该样本决定性因子的题目”（读取完整答卷，仅诊断上界），
   纠正率能提高到多少？——用于判断瓶颈是“信息不足”还是“选题没问到点上”。

Oracle 只作理论上界，不构成可部署算法。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import load_dataset, split_indices  # noqa: E402
from p3c.engine import continue_from_state  # noqa: E402
from p3c.orders import EigSelector  # noqa: E402
from p3c.pipeline import (  # noqa: E402
    KMAX,
    build_context,
    evaluate_on_test,
    get_trajectories,
    rule_from_row,
    select_operating_point,
)


class OracleFactorSelector:
    """Oracle：优先补问该样本“最大因子”的题目，其余按题号顺序。

    读取完整答卷才能确定最大因子，因此**只能是诊断上界**。
    """

    def __init__(self, priority: np.ndarray):
        # priority: (n, 90) 每行的补问优先顺序（0-based 题号）
        self.priority = priority

    def select(self, model, Z, asked, p_now):
        n = Z.shape[0]
        out = np.empty(n, dtype=np.int16)
        for i in range(n):
            cand = self.priority[i]
            free = cand[~asked[i][cand]]
            out[i] = int(free[0]) if free.size else int(np.argmax(~asked[i]))
        return out


def build_priority(ds, rows: np.ndarray) -> np.ndarray:
    X = ds.X[rows]
    means = np.column_stack(
        [X[:, np.asarray(C.FACTOR_ITEMS[n]) - 1].mean(axis=1) for n in C.MAIN_FACTORS]
    )
    top = means.argmax(axis=1)
    priority = np.empty((len(rows), 90), dtype=np.int16)
    for i, f in enumerate(top):
        fac = np.asarray(C.FACTOR_ITEMS[C.MAIN_FACTORS[f]]) - 1
        rest = np.setdiff1d(np.arange(90), fac)
        priority[i] = np.concatenate([fac, rest])
    return priority


def main() -> None:
    ds = load_dataset()
    rows_out = []
    for seed in C.SEEDS:
        ctx = build_context(ds, seed)
        y_va = ds.y[ctx.idx["val"]]
        y_te = ds.y[ctx.idx["test"]]
        g_te = ds.group[ctx.idx["test"]]
        traj_va = get_trajectories(ctx, ds, "val", "eig_dynamic")
        traj_te = get_trajectories(ctx, ds, "test", "eig_dynamic")
        op = select_operating_point(traj_va["PS"], y_va, "S3")
        rule = rule_from_row(op)
        out = evaluate_on_test(traj_te["PS"], rule)
        pos = y_te == 1
        s1 = np.isin(g_te, [1, 2, 3])
        fn_early = pos & s1 & (out["pred"] == 0) & (out["reason"] == 3)
        rows = np.where(fn_early)[0]
        if rows.size == 0:
            continue
        cost = out["cost"].astype(int)
        kmax_extra = KMAX - rule.max_items

        for policy in ("eig_continue", "oracle_factor_first"):
            if policy == "eig_continue":
                selector = EigSelector(ctx.tables, pool=C.CANDIDATE_POOL)
                pr = None
            else:
                pr = build_priority(ds, rows)
                selector = OracleFactorSelector(pr)
            cf = continue_from_state(
                ctx.model,
                ds.X[ctx.idx["test"]],
                rows,
                traj_te["items"],
                cost,
                selector,
                kmax_extra,
                hi=rule.hi,
                thr=rule.thr,
            )
            extra = cf["extra_items"]
            flipped = cf["flipped"]
            within10 = flipped & (extra <= 10)
            rows_out.append(
                {
                    "seed": seed,
                    "policy": policy,
                    "n_cases": int(rows.size),
                    "n_flipped": int(flipped.sum()),
                    "flipped_rate": float(flipped.mean()),
                    "n_flipped_within_10": int(within10.sum()),
                    "flipped_within_10_rate": float(within10.mean()),
                    "extra_items_median": float(np.nanmedian(extra)) if np.any(flipped) else float("nan"),
                    "extra_items_p25": float(np.nanpercentile(extra, 25)) if np.any(flipped) else float("nan"),
                    "extra_items_p75": float(np.nanpercentile(extra, 75)) if np.any(flipped) else float("nan"),
                    "budget": int(rule.max_items),
                    "hi": rule.hi,
                    "thr": rule.thr,
                    "note": (
                        "oracle_factor_first 读取完整答卷确定最大因子，仅作诊断上界，不可部署"
                        if policy == "oracle_factor_first"
                        else "与主实验同一 EIG 策略继续提问，仅关闭提前判阴"
                    ),
                }
            )
        print(f"[seed {seed}] n_cases={rows.size} done", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(C.OUTPUT_DIR / "oracle_continuation_diagnostic.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
