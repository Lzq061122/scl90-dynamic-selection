r"""EXP-02C 步骤 4：候选题收益的**真实历史作答回放验证**（规范 2.9 硬要求）。

为什么需要这一步
----------------
`risk_aware_review` / `standard_greedy_review` 选题时用的是**模型预计**的期望收益
（期望熵下降 / 期望漏报代价下降）。预计不等于实现——规范明确禁止只报模型预计值。
本脚本用**真实历史作答**回放三种验证：

A. 候选级反事实验证（同一 start state、同一候选池）
   对每个候选题目 j：`预测收益` vs `若真的问 j，该受测者真实作答会带来多少收益`。
   然后看 (a) 预测收益分位越高、实现收益是否越高；(b) 题内 Spearman 相关；
   (c) 被选中的题是否优于候选池的随机题。
B. 决策臂逐步验证
   每个 arm 每一步的 `预测收益` 与 `真实作答带来的收益` 对照，并统计该步是否真的
   把判定从"阴"翻成"阳"（decision flip）。
C. 题目级实现收益
   实际被问到的 (受测者, 题目) 对按题目聚合：被问次数、实现 p 变化、翻阳率。

产出
----
`outputs/c/c_replay_validation.csv`（聚合；无逐人字段）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\c_04_replay_validation.py [--n-cand 600]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import policies as P  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cand", type=int, default=600, help="候选级反事实验证的受测者数")
    args = ap.parse_args()
    t0 = time.time()

    C.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    out_dir = C.sub_dir("c")
    pool_dir = C.TRACE_DIR / "c_pool"
    arm_dir = C.TRACE_DIR / "c_arms"
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    fixed_order, _ = L.build_fixed_review_order(ds)
    gate = float(np.load(pool_dir / "gate.npy")[0])

    rows: list[dict] = []

    for baseline in L.BASELINES:
        pool = L.Pool.load(pool_dir / f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        n = pool.n

        # ==================================================================
        # A. 候选级反事实验证（真实作答回放）
        # ==================================================================
        rng = np.random.default_rng(L.CANDIDATE_REPLAY_SEED)
        m = int(min(args.n_cand, n))
        sub_pos = np.sort(rng.choice(n, size=m, replace=False))
        items_sub = pool.items[sub_pos]
        ans_sub = pool.answers[sub_pos]
        st = L.make_prefix_state(ds, pool.rows[sub_pos], items_sub, ans_sub)
        obs = env.observe(st)
        rows_real = pool.rows[sub_pos]
        cand = base_probe.candidate_pool(obs, pool=L.CANDIDATE_POOL)
        answered = np.asarray(obs["answered"], dtype=bool)
        rr = np.arange(m)

        p_now = base_probe.predict_obs(obs)
        q_now = hard_probe.predict_obs(obs)
        l_now = L._risk(p_now)
        r_now = L._bayes_risk(q_now)

        pred_std = np.full(cand.shape, np.nan)
        real_std = np.full(cand.shape, np.nan)
        pred_rsk = np.full(cand.shape, np.nan)
        real_rsk = np.full(cand.shape, np.nan)
        for c in range(cand.shape[1]):
            item = cand[:, c]
            ok = (item >= 1) & (~answered[rr, np.clip(item - 1, 0, C.N_ITEMS - 1)])
            if not ok.any():
                continue
            safe = np.where(ok, item, cand[:, 0])
            w = base_probe.answer_weights(obs, safe)
            pa = base_probe.predict_after(obs, safe)
            qa = hard_probe.predict_after(obs, safe)
            a_real = ds.X[rows_real, np.clip(safe - 1, 0, C.N_ITEMS - 1)].astype(int)
            pred_std[:, c] = np.where(ok, l_now - (w * L._risk(pa)).sum(axis=1), np.nan)
            pred_rsk[:, c] = np.where(ok, r_now - (w * L._bayes_risk(qa)).sum(axis=1), np.nan)
            real_std[:, c] = np.where(ok, l_now - L._risk(pa[rr, a_real]), np.nan)
            real_rsk[:, c] = np.where(ok, r_now - L._bayes_risk(qa[rr, a_real]), np.nan)
        print(f"[{baseline}] 候选级回放完成：{m} 人 × {cand.shape[1]} 候选（{time.time() - t0:.0f}s）")

        for name, pred, real in (("standard", pred_std, real_std), ("risk", pred_rsk, real_rsk)):
            f = np.isfinite(pred) & np.isfinite(real)
            pv, rv = pred[f], real[f]
            # (a) 预测收益分位 vs 实现收益
            qs = np.quantile(pv, np.linspace(0, 1, 11))
            dec = np.clip(np.digitize(pv, qs[1:-1], right=True), 0, 9)
            for d in range(10):
                msk = dec == d
                if not msk.any():
                    continue
                rows.append({
                    "section": "A_candidate_decile", "check": f"{name}_predicted_gain_decile",
                    "baseline": baseline, "arm": "", "L": np.nan, "item": np.nan,
                    "decile": d + 1, "n_units": int(msk.sum()),
                    "predicted_mean": float(pv[msk].mean()),
                    "realized_mean": float(rv[msk].mean()),
                    "random_expectation": float(rv.mean()),
                    "ratio": float(rv[msk].mean() / pv[msk].mean()) if pv[msk].mean() else np.nan,
                    "spearman": np.nan, "flip_rate": np.nan,
                    "note": "预测收益同分位内的实现收益（真实作答回放，非模型预计）",
                })
            # (b) 总体 Spearman（跨 (受测者,候选) 对）
            rho = float(stats.spearmanr(pv, rv).statistic) if pv.size > 10 else np.nan
            # (c) 每题取预测最优 vs 候选均值（同一受测者内比较，天然配对）
            best = np.nanargmax(np.where(np.isfinite(pred), pred, -np.inf), axis=1)
            chosen_real = real[rr, best]
            mean_real = np.nanmean(real, axis=1)
            rows.append({
                "section": "A_candidate_rank", "check": f"{name}_spearman_pred_vs_realized",
                "baseline": baseline, "arm": "", "L": np.nan, "item": np.nan,
                "decile": np.nan, "n_units": int(pv.size),
                "predicted_mean": float(pv.mean()), "realized_mean": float(rv.mean()),
                "random_expectation": float(rv.mean()), "ratio": np.nan,
                "spearman": rho, "flip_rate": np.nan,
                "note": "跨 (受测者,候选) 对的 Spearman(pred, realized)；>0 表示预测排序有信息",
            })
            rows.append({
                "section": "A_candidate_rank", "check": f"{name}_top1_vs_candidate_mean",
                "baseline": baseline, "arm": "", "L": np.nan, "item": np.nan,
                "decile": np.nan, "n_units": int(m),
                "predicted_mean": float(np.nanmean(np.where(np.isfinite(pred), pred, np.nan))),
                "realized_mean": float(np.nanmean(chosen_real)),
                "random_expectation": float(np.nanmean(mean_real)),
                "ratio": (float(np.nanmean(chosen_real) / np.nanmean(mean_real))
                          if np.nanmean(mean_real) else np.nan),
                "spearman": np.nan, "flip_rate": float(np.nanmean(chosen_real > mean_real)),
                "note": ("被选中题目的实现收益 vs 候选池平均实现收益；flip_rate = 选中题优于"
                         "候选均值的人数比例"),
            })

        # ==================================================================
        # B/C. 决策臂逐步验证（重跑同一确定性流程，读逐步记录）
        # ==================================================================
        def policy_factory(b=baseline):
            return P.build(b, ds=ds, probe=base_probe, seed=L.SEED)

        q0 = hard_probe.predict_obs(env.observe(pool.state))
        mask_sel = q0 >= gate
        grep_items: dict[str, list] = {}
        for arm in (L.ARM_STANDARD, L.ARM_RISK, L.ARM_SELECTIVE, L.ARM_FIXED, L.ARM_RANDOM):
            run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm,
                            l_max=L.REVIEW_LMAX, fixed_order=fixed_order,
                            base_policy_factory=policy_factory,
                            mask=mask_sel if arm == L.ARM_SELECTIVE else None)
            obj_risk = arm in (L.ARM_RISK, L.ARM_SELECTIVE)
            for k in range(L.REVIEW_LMAX):
                act = run.depth > k
                if not act.any():
                    break
                items_k = run.items[act, k]
                pre = run.p[act, k]
                post_p = run.p[act, k + 1]
                predv = run.pred_value[act, k]
                flip = float(((pre < L.STOP_TAU) & (post_p >= L.STOP_TAU)).mean())
                real_gain = (L._risk(pre) - L._risk(post_p)) if not obj_risk else None
                rows.append({
                    "section": "B_arm_step", "check": "predicted_vs_realized_gain",
                    "baseline": baseline, "arm": arm, "L": k + 1, "item": np.nan,
                    "decile": np.nan, "n_units": int(act.sum()),
                    "predicted_mean": float(np.nanmean(predv)) if np.isfinite(predv).any() else np.nan,
                    "realized_mean": (float(np.nanmean(real_gain)) if real_gain is not None
                                      else float(np.nanmean(L._risk(pre) - L._risk(post_p)))),
                    "random_expectation": float(np.mean(pre)),
                    "ratio": np.nan, "spearman": np.nan, "flip_rate": flip,
                    "note": ("第 k 步的实际追加：predicted_mean = 模型预计收益；realized_mean = "
                             "真实作答后的风险变化；flip_rate = 该步把判定从阴翻阳的比例"
                             "（risk/selective 行 realized 用基础探针 p 表达，仅作可比参照）"),
                })
                for it, g, pp_, pa_ in zip(items_k, np.nan_to_num(predv, nan=np.nan),
                                           pre, post_p):
                    grep_items.setdefault(int(it), []).append(
                        (float(pp_), float(pa_), float(g) if np.isfinite(g) else np.nan)
                    )
        # C. 题目级实现收益
        item_rows = []
        for it, rec in grep_items.items():
            arr = np.asarray(rec, dtype=float)
            item_rows.append({
                "item": it, "times_asked": int(arr.shape[0]),
                "pre_mean": float(arr[:, 0].mean()), "post_mean": float(arr[:, 1].mean()),
                "realized_gain": float((L._risk(arr[:, 0]) - L._risk(arr[:, 1])).mean()),
                "flip_rate": float(((arr[:, 0] < L.STOP_TAU) & (arr[:, 1] >= L.STOP_TAU)).mean()),
                "predicted_mean": float(np.nanmean(arr[:, 2])) if np.isfinite(arr[:, 2]).any()
                else np.nan,
            })
        it_df = pd.DataFrame(item_rows).sort_values("times_asked", ascending=False).head(15)
        for _, r in it_df.iterrows():
            rows.append({
                "section": "C_item_level", "check": "item_realized_gain",
                "baseline": baseline, "arm": "all_greedy_arms", "L": np.nan,
                "item": int(r["item"]), "decile": np.nan, "n_units": int(r["times_asked"]),
                "predicted_mean": float(r["predicted_mean"]),
                "realized_mean": float(r["realized_gain"]),
                "random_expectation": float(r["pre_mean"]),
                "ratio": np.nan, "spearman": np.nan, "flip_rate": float(r["flip_rate"]),
                "note": "按题目聚合的实际被问结果（Top15 次数）：真实作答带来的风险变化与翻阳率",
            })
        print(f"[{baseline}] 决策臂逐步验证完成（{time.time() - t0:.0f}s）")

    out = pd.DataFrame(rows)
    out["info_scope"] = L.INFO_SCOPE
    out.to_csv(out_dir / "c_replay_validation.csv", index=False, encoding="utf-8-sig")
    print(f"\n[完成] c_replay_validation.csv {len(out)} 行；用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
