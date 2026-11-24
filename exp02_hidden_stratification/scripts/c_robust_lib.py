r"""EXP-02C 稳健性补充：把 t6 的同一套机制**参数化**（判阴阈值 tau / 最小题量 kmin）。

设计原则
--------
**同一套机制，只拧一个旋钮**：复核池构建、8 个策略、2 个对照臂、共享判定分类器、
聚类 bootstrap、McNemar 全部复用 `c_lib`，唯一变化的是 `(tau, k_min)`。
这样 A/B 两组的差异只能来自旋钮，不可能来自"换了实现"。

实现要点
--------
`c_lib` 里 `STOP_TAU` / `STOP_KMIN` 是模块级全局，函数体在**调用时**读取，
所以 `configure()` 直接改这两个全局即可。唯一在**导入时**绑定默认值的是
`c_lib._bayes_risk(q, tau=STOP_TAU)`（`risk_aware` 的漏报代价口径），
因此 `configure()` 同时修 `__defaults__`，保证"判定阈值"与"漏报代价口径"始终同一个 tau。

不改动 `outputs/c/` 的任何文件：本模块只写 `outputs/c_robust/` 与 `outputs/_traces/c_robust/`。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402

ROBUST_SUB = "c_robust"
ROBUST_DIR = C.OUTPUT_DIR / ROBUST_SUB
ROBUST_TRACE = C.TRACE_DIR / ROBUST_SUB

BUDGETS = tuple(C.BUDGETS_L)             # (1, 3, 5, 10)
ARMS = L.ARMS_MAIN + L.CONFOUND_ARMS     # 8 策略 + uniform_delay + severity_gated_review


def ensure_dirs() -> None:
    ROBUST_DIR.mkdir(parents=True, exist_ok=True)
    ROBUST_TRACE.mkdir(parents=True, exist_ok=True)


def configure(tau: float, kmin: int) -> None:
    """把 c_lib 的停止规则整体切到 (tau, kmin)。"""
    L.STOP_TAU = float(tau)
    L.STOP_KMIN = int(kmin)
    # _bayes_risk 的默认 tau 在导入时已绑定，必须同步，否则 risk_aware 的代价口径与判定口径不一致
    L._bayes_risk.__defaults__ = (float(tau),)


def calib_gate(ds: D.Dataset, base_probe, hard_probe, baseline: str) -> tuple[float, int]:
    """selective 的门槛仍在 **calib** 上按分位数标定（不看任何召回结果）。"""
    env_cal = E.SequentialEnv(ds, "train")
    cal_ids = env_cal.sample_ids(None, view="calib", seed=C.SPLIT_SEED)
    cal_pool, _ = L.build_pool(ds, env_cal, cal_ids, baseline, base_probe)
    q_cal = hard_probe.predict_obs(env_cal.observe(cal_pool.state))
    gate = float(np.quantile(q_cal, 1.0 - L.SELECTIVE_GATE_FRACTION))
    return gate, cal_pool.n


def depth_matched_uniform(total_items: int, n: int) -> np.ndarray:
    base = int(total_items // n)
    rem = int(total_items - base * n)
    depth = np.full(n, base, dtype=np.int64)
    if rem:
        rng = np.random.default_rng(L.RANDOM_REVIEW_SEED)
        idx = rng.choice(n, size=rem, replace=False)
        depth[idx] += 1
    return depth


def run_config(
    ds: D.Dataset,
    strata: pd.DataFrame,
    base_probe,
    hard_probe,
    fixed_order: np.ndarray,
    *,
    label: str,
    tau: float,
    kmin: int,
    baseline: str = C.FIXED_HIGH_VALUE,
    l_max: int = max(BUDGETS),
) -> dict:
    """在给定 (tau, kmin) 下重建复核池并跑全部臂。返回一个 config 结果包。"""
    configure(tau, kmin)
    env = E.SequentialEnv(ds, C.REPORT_SPLIT)
    ids = env.sample_ids(None, seed=C.SPLIT_SEED)
    pool, _ = L.build_pool(ds, env, ids, baseline, base_probe)
    post = env.post_hoc(pool.state)
    y = np.asarray(post["y"], dtype=int)
    grp = np.asarray(post["group"], dtype=object)
    clusters = np.asarray(post["pattern_hash"], dtype=object)
    n = pool.n
    gate, cal_pool_n = calib_gate(ds, base_probe, hard_probe, baseline)

    obs0 = env.observe(pool.state)
    q0 = hard_probe.predict_obs(obs0)
    mask_sel = q0 >= gate
    sev0 = L.observed_severity(obs0)
    mask_sev = L.topk_mask(sev0, int(mask_sel.sum()))

    def policy_factory():
        return P.build(baseline, ds=ds, probe=base_probe, seed=L.SEED)

    runs: dict[str, L.ArmRun] = {}
    for arm in ARMS:
        if arm == L.ARM_IMMEDIATE:
            run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm, l_max=1)
        elif arm == L.ARM_SELECTIVE:
            run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm,
                            l_max=l_max, mask=mask_sel)
        elif arm == L.ARM_SEVERITY:
            run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm,
                            l_max=l_max, mask=mask_sev)
        elif arm == L.ARM_UNIFORM_DELAY:
            continue
        else:
            run = L.run_arm(ds, env, pool, base_probe, hard_probe, arm,
                            l_max=l_max, fixed_order=fixed_order,
                            base_policy_factory=policy_factory)
        dmax = float(np.max(np.abs(run.p[:, 0] - pool.p_stop)))
        if dmax > 1e-12:
            raise AssertionError(f"[{label}] {arm}: 起点概率与池快照不一致 {dmax:.2e}")
        runs[arm] = run

    # uniform_delay：同选题机制、不筛选人群、逐 L 对齐 selective 的总题量
    uni_depths = {l: depth_matched_uniform(int(mask_sel.sum()) * int(l), n) for l in BUDGETS}
    lmax_uni = int(max(int(d.max()) for d in uni_depths.values()))
    run_uni = L.run_arm(ds, env, pool, base_probe, hard_probe, L.ARM_UNIFORM_DELAY,
                        l_max=max(lmax_uni, 1), fixed_order=fixed_order,
                        depth_override=np.full(n, lmax_uni, dtype=np.int64))
    if float(np.max(np.abs(run_uni.p[:, 0] - pool.p_stop))) > 1e-12:
        raise AssertionError(f"[{label}] uniform_delay: 起点概率与池快照不一致")
    runs[L.ARM_UNIFORM_DELAY] = run_uni

    return {
        "label": label, "tau": float(tau), "kmin": int(kmin), "baseline": baseline,
        "env": env, "pool": pool, "post": post, "y": y, "grp": grp, "clusters": clusters,
        "n": n, "gate": gate, "cal_pool_n": cal_pool_n,
        "n_sel": int(mask_sel.sum()), "n_sev": int(mask_sev.sum()),
        "runs": runs, "uni_depths": uni_depths, "budgets": BUDGETS,
        "strata": strata,
    }


def p_final_for(cfg: dict, arm: str, l: int) -> tuple[np.ndarray, np.ndarray]:
    """(最终概率, 该受测者实际追加题量) —— 每人只取属于自己的那一列。"""
    run = cfg["runs"][arm]
    if arm == L.ARM_IMMEDIATE:
        return run.p[:, 0], np.zeros(cfg["n"], dtype=np.int64)
    if arm == L.ARM_UNIFORM_DELAY:
        d = cfg["uni_depths"][l]
        dd = np.clip(d, 0, run.p.shape[1] - 1)
        return run.p[np.arange(cfg["n"]), dd], d
    return run.p_at(l), np.minimum(run.depth, int(l))


def summarize_config(cfg: dict, *, reps: int = 400) -> pd.DataFrame:
    """把一组 config 压成一张长表（每行 = 一个臂 × 一个预算）。"""
    y, clusters, n = cfg["y"], cfg["clusters"], cfg["n"]
    pos = int((y == 1).sum())
    rows = []
    finals: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for arm in ARMS:
        for l in cfg["budgets"]:
            pf, depth = p_final_for(cfg, arm, l)
            finals[(arm, l)] = (pf, depth)
    for l in cfg["budgets"]:
        ref_pf, ref_depth = finals[(L.ARM_CONTINUE, l)]
        for arm in ARMS:
            pf, depth = finals[(arm, l)]
            pred = (pf >= cfg["tau"]).astype(int)
            rec = (y == 1) & (pred == 1)
            fp = (y == 0) & (pred == 1)
            ref_rec = (y == 1) & ((ref_pf >= cfg["tau"]).astype(int) == 1)
            ref_fp = (y == 0) & ((ref_pf >= cfg["tau"]).astype(int) == 1)
            c_r = L.cluster_boot_rate_diff(clusters, rec, ref_rec, reps=reps)
            c_f = L.cluster_boot_rate_diff(clusters, fp, ref_fp, reps=reps)
            mc = V.mcnemar_exact(np.ones(pos, dtype=int),
                                 rec[y == 1].astype(int), ref_rec[y == 1].astype(int))
            added = int(depth.sum())
            n_rec, n_fp = int(rec.sum()), int(fp.sum())
            rows.append({
                "config": cfg["label"], "tau": cfg["tau"], "kmin": cfg["kmin"],
                "baseline": cfg["baseline"], "arm": arm,
                "role": "confound_arm" if arm in L.CONFOUND_ARMS else "strategy",
                "label_zh": L.ARM_LABELS_ZH.get(arm, ""), "L": int(l),
                "pool_n": n, "pool_pos": pos, "pool_neg": int((y == 0).sum()),
                "recovered": n_rec, "new_fp": n_fp,
                "recall": V.safe_ratio(n_rec, pos),
                "recovered_per_1000": 1000.0 * n_rec / n,
                "new_fp_per_1000": 1000.0 * n_fp / n,
                "d_recovered_per_1000": c_r["diff_per_1000"],
                "d_recovered_lo": c_r["lo"], "d_recovered_hi": c_r["hi"],
                "point": c_r["diff_per_1000"], "lo": c_r["lo"], "hi": c_r["hi"],
                "p_value_recommended": mc["p_value"], "mcnemar_b": mc["b"],
                "mcnemar_c": mc["c"], "p_value_test": "mcnemar_exact",
                "d_new_fp_per_1000": c_f["diff_per_1000"],
                "added_items_total": added, "added_items_mean": added / n,
                "added_items_per_1000": 1000.0 * added / n,
                "items_per_recovered": V.safe_ratio(added, n_rec),
                "gate_recall": V.n_gate(pos), "gate_records": V.n_gate(n),
                "threshold_from_calib": float(cfg["tau"]),
                "threshold_selected_in_sample": False, "degenerate": False,
                "n_clusters": int(pd.unique(clusters).size), "n_boot": c_r["n_boot"],
                "selective_gate": cfg["gate"], "calib_pool_n": cfg["cal_pool_n"],
                "n_selective": cfg["n_sel"], "n_severity": cfg["n_sev"],
                "info_scope": L.INFO_SCOPE,
            })
    df = pd.DataFrame(rows)
    # 关键：selective / severity 的成对差（第 6 种解释是否仍被打平）
    key = ["config", "L"]
    sel = df[df["arm"] == L.ARM_SELECTIVE].set_index(key)
    sev = df[df["arm"] == L.ARM_SEVERITY].set_index(key)
    gap_rec = (sel["recovered"] - sev["recovered"]).rename("pair_delta_recovered")
    gap_fp = (sel["new_fp"] - sev["new_fp"]).rename("pair_delta_new_fp")
    gap_d = (sel["d_recovered_per_1000"] - sev["d_recovered_per_1000"]).rename(
        "pair_delta_d_vs_continue")
    df = df.merge(pd.concat([gap_rec, gap_fp, gap_d], axis=1).reset_index(), on=key, how="left")
    df.loc[df["arm"] == L.ARM_SEVERITY, ["pair_delta_recovered", "pair_delta_new_fp",
                                         "pair_delta_d_vs_continue"]] *= -1
    return df
