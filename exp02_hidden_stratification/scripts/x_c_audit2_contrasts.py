r"""EXP-02C 对抗性复核（第二块）：**关键对比的重算与配对检验**。

第一块（`x_c_audit.py`）已经独立复现了 e02c 的逐臂挽回人数与回放指标。这一块只做
三件在报告里起决定作用的事，全部用**我自己的 arm 实现**（不调用 `c_lib.run_arm`）：

1. `risk_aware_review` 在 L=1/3/5 与 `severity_gated_review` 的挽回人数是否真的逐位相等；
   若相等，是不是因为"可挽回者全部落在高严重度半区"（结构原因），而不是巧合。
2. **规范 2.9 的"普通复核"对照是 `random_review`**：`risk_aware` vs `random_review`
   才是"定向复核是否优于普通复核"的直接检验（两者都审全体、题量相同）；
   e02c 的主表用的是 `continue_original`，这是另一个问题。这里给出配对 McNemar + 聚类 CI。
3. `fixed_review` / `rule_aware` / `risk_aware` 在 L=3–5 的领先是否稳健（配对检验）。

输出
----
`outputs/x_c/audit_c_contrasts.csv`    对比表（每基线 × L × 对比：人数、每千人、CI、McNemar p）
`outputs/x_c/audit_c_gate_structure.csv` 门控结构（可挽回者与严重度半区的包含关系）

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\x_c_audit2_contrasts.py
"""

from __future__ import annotations

import sys
import time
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

OUT = C.OUTPUT_DIR / "x_c"
TRACE_POOL = C.TRACE_DIR / "c_pool"
TRACE_ARMS = C.TRACE_DIR / "c_arms"
TAU = L.STOP_TAU
N_ITEMS = C.N_ITEMS
BUDGETS = list(L.REVIEW_BUDGETS)
LMAX = max(BUDGETS)
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def bayes_risk(q):
    q = np.asarray(q, float)
    return np.where(q < TAU, L.C_FN * q, L.C_FP * (1.0 - q))


def conserv_risk(p):
    p = np.asarray(p, float)
    return np.minimum(p, 1.0 - p)


def pick_risk(base_probe, hard_probe, obs):
    cand = base_probe.candidate_pool(obs, pool=L.CANDIDATE_POOL)
    answered = np.asarray(obs["answered"], bool)
    n, nc = cand.shape
    rows = np.arange(n)
    score_now = bayes_risk(hard_probe.predict_obs(obs))
    best_val = np.full(n, -np.inf)
    best_item = np.full(n, -1, np.int64)
    for c in range(nc):
        item = cand[:, c]
        valid = (item >= 1) & (~answered[rows, np.clip(item - 1, 0, N_ITEMS - 1)])
        if not valid.any():
            continue
        safe = np.where(valid, item, 1)
        w = hard_probe.answer_weights(obs, safe)
        val = score_now - (w * bayes_risk(hard_probe.predict_after(obs, safe))).sum(1)
        better = valid & (val > best_val + 1e-12)
        best_val = np.where(better, val, best_val)
        best_item = np.where(better, item, best_item)
    need = best_item < 1
    for i in np.where(need)[0]:
        rem = np.where(~answered[i])[0]
        best_item[i] = int(rem[0]) + 1 if rem.size else 1
    return best_item


def pick_random(obs, rng):
    answered = np.asarray(obs["answered"], bool)
    n, p = answered.shape
    u = rng.random((n, p))
    u[answered] = 2.0
    return (np.argmin(u, axis=1) + 1).astype(np.int64)


def pick_fixed(order, obs):
    answered = np.asarray(obs["answered"], bool)
    seq = np.asarray(order, np.int64)
    mat = answered[:, seq - 1]
    first = np.argmax(~mat, axis=1)
    out = seq[first].astype(np.int64)
    full = mat.all(axis=1)
    for i in np.where(full)[0]:
        rem = np.where(~answered[i])[0]
        out[i] = int(rem[0]) + 1 if rem.size else 1
    return out


def run_arm_mine(env, pool, base_probe, hard_probe, *, kind, mask=None, l_max=LMAX,
                 fixed_order=None, seed=L.RANDOM_REVIEW_SEED):
    st = pool.state.copy()
    n = st.n
    if mask is None:
        mask = np.ones(n, bool)
    depth = np.where(mask, l_max, 0).astype(np.int64)
    p0 = base_probe.predict_obs(env.observe(st))
    pmat = np.full((n, l_max + 1), np.nan)
    pmat[:, 0] = p0
    items = np.full((n, l_max), -1, np.int64)
    rng = np.random.default_rng(seed)
    done = np.zeros(n, bool)
    for k in range(int(depth.max()) if n else 0):
        obs = env.observe(st)
        active = (~done) & (depth > k)
        if not active.any():
            break
        if kind == "risk":
            nxt = pick_risk(base_probe, hard_probe, obs)
        elif kind == "random":
            nxt = pick_random(obs, rng)
        elif kind == "fixed":
            nxt = pick_fixed(fixed_order, obs)
        else:
            raise ValueError(kind)
        if not active.all():
            for i in np.where(~active)[0]:
                rem = np.where(~obs["answered"][i])[0]
                nxt[i] = int(rem[0]) + 1 if rem.size else 1
        _s, st = env.step(st, nxt)
        for i in np.where(active)[0]:
            items[i, k] = int(nxt[i])
        pmat[:, k + 1] = base_probe.predict_obs(env.observe(st))
        done |= active & (k + 1 >= depth)
    return {"pmat": pmat, "depth": depth, "items": items, "p0": p0}


def p_at(run, l):
    d = np.clip(np.minimum(run["depth"], l), 0, run["pmat"].shape[1] - 1)
    return run["pmat"][np.arange(run["depth"].size), d]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    gate = float(np.load(TRACE_POOL / "gate.npy")[0])
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    fixed_order, _ = L.build_fixed_review_order(ds)
    log(f"就绪 gate={gate:.6f}")

    cmp_rows, gate_rows = [], []
    for baseline in L.BASELINES:
        pool = L.Pool.load(TRACE_POOL / f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        y = ds.y[pool.rows].astype(int)
        grp = ds.group_name[pool.rows]
        cl = pool.state.idx  # 占位（见下：聚类用 pattern_hash）
        cl = ds.pattern_hash[pool.rows]
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        obs0 = env.observe(pool.state)
        q0 = hard_probe.predict_obs(obs0)
        sev0 = L.observed_severity(obs0)
        mask_sel = q0 >= gate
        mask_sev = L.topk_mask(sev0, int(mask_sel.sum()))
        n = pool.n

        runs = {
            "risk_aware_review": run_arm_mine(env, pool, base_probe, hard_probe, kind="risk"),
            "random_review": run_arm_mine(env, pool, base_probe, hard_probe, kind="random"),
            "fixed_review": run_arm_mine(env, pool, base_probe, hard_probe, kind="fixed",
                                         fixed_order=fixed_order),
            "severity_gated_review": run_arm_mine(env, pool, base_probe, hard_probe, kind="risk",
                                                  mask=mask_sev),
            "selective_review": run_arm_mine(env, pool, base_probe, hard_probe, kind="risk",
                                             mask=mask_sel),
        }
        # 与 e02c 轨迹对账（确认我的 arm 实现确实复现了它的主张）
        for arm, key in (("risk_aware_review", "risk_aware_review"),
                         ("random_review", "random_review"),
                         ("severity_gated_review", "severity_gated_review"),
                         ("selective_review", "selective_review")):
            diffs = []
            for l in BUDGETS:
                z = np.load(TRACE_ARMS / f"{baseline}__{arm}__L{l}.npz")
                diffs.append(float(np.max(np.abs(z["p_final"] - p_at(runs[key], l)))))
            log(f"[{baseline}] {arm}: 与轨迹的最大 |Δp| = {max(diffs):.2e}")

        def rec_of(run, l):
            return (y == 1) & (p_at(run, l) >= TAU)

        # ---------- 1. risk_aware 与 severity 的逐位比较 ----------
        for l in BUDGETS:
            a, b = rec_of(runs["risk_aware_review"], l), rec_of(runs["severity_gated_review"], l)
            s = rec_of(runs["selective_review"], l)
            mc = V.mcnemar_exact(np.ones(int((y == 1).sum()), int),
                                 a[y == 1].astype(int), b[y == 1].astype(int))
            ci = L.cluster_boot_rate_diff(cl, a, b, reps=1000)
            cmp_rows.append({
                "baseline": baseline, "L": l,
                "contrast": "risk_aware vs severity_gated",
                "n_a": int(a.sum()), "n_b": int(b.sum()),
                "d_per_1000": ci["diff_per_1000"], "lo": ci["lo"], "hi": ci["hi"],
                "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "p_value": mc["p_value"],
                "equal_counts": bool(int(a.sum()) == int(b.sum())),
                "note": "两者都只审一半人？不：risk_aware 审全体、severity 审 639 人",
            })
            cmp_rows.append({
                "baseline": baseline, "L": l,
                "contrast": "selective vs severity_gated",
                "n_a": int(s.sum()), "n_b": int(b.sum()),
                "d_per_1000": L.cluster_boot_rate_diff(cl, s, b, reps=1000)["diff_per_1000"],
                "lo": L.cluster_boot_rate_diff(cl, s, b, reps=1000)["lo"],
                "hi": L.cluster_boot_rate_diff(cl, s, b, reps=1000)["hi"],
                "p_value": V.mcnemar_exact(np.ones(int((y == 1).sum()), int),
                                           s[y == 1].astype(int),
                                           b[y == 1].astype(int))["p_value"],
                "equal_counts": bool(int(s.sum()) == int(b.sum())),
                "note": "e02c 的 C6 行比较的是这一对；其 note 引用的 64/97/122 属 risk_aware",
            })

        # ---------- 2. 定向 vs 普通（规范 2.9 的 random_review） ----------
        for l in BUDGETS:
            a = rec_of(runs["risk_aware_review"], l)
            b = rec_of(runs["random_review"], l)
            ci = L.cluster_boot_rate_diff(cl, a, b, reps=1000)
            mc = V.mcnemar_exact(np.ones(int((y == 1).sum()), int),
                                 a[y == 1].astype(int), b[y == 1].astype(int))
            cmp_rows.append({
                "baseline": baseline, "L": l,
                "contrast": "risk_aware vs random_review（定向 vs 普通，同题量）",
                "n_a": int(a.sum()), "n_b": int(b.sum()),
                "d_per_1000": ci["diff_per_1000"], "lo": ci["lo"], "hi": ci["hi"],
                "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "p_value": mc["p_value"],
                "equal_counts": False,
                "note": "两者都审全体、每人同一 L；唯一差别是选题机制 → 规范 2.9 的"
                        "'定向复核优于普通复核'直接检验",
            })

        # ---------- 3. fixed_review / rule_aware 的稳健性（vs risk_aware） ----------
        for l in BUDGETS:
            a = rec_of(runs["fixed_review"], l)
            b = rec_of(runs["risk_aware_review"], l)
            ci = L.cluster_boot_rate_diff(cl, a, b, reps=1000)
            mc = V.mcnemar_exact(np.ones(int((y == 1).sum()), int),
                                 a[y == 1].astype(int), b[y == 1].astype(int))
            cmp_rows.append({
                "baseline": baseline, "L": l,
                "contrast": "fixed_review vs risk_aware",
                "n_a": int(a.sum()), "n_b": int(b.sum()),
                "d_per_1000": ci["diff_per_1000"], "lo": ci["lo"], "hi": ci["hi"],
                "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "p_value": mc["p_value"],
                "equal_counts": False,
                "note": "统一复核题序 vs 风险感知选题（都审全体、同题量）",
            })

        # ---------- 4. 门控结构：可挽回者是否全在高严重度半区 ----------
        same_path, n_masked = 0, int(mask_sev.sum())
        for i in np.where(mask_sev)[0]:
            a = runs["risk_aware_review"]["items"][i]
            b = runs["severity_gated_review"]["items"][i]
            same_path += int(np.array_equal(a[a >= 1], b[b >= 1]))
        for l in BUDGETS:
            a = rec_of(runs["risk_aware_review"], l)
            b = rec_of(runs["severity_gated_review"], l)
            outside_sev = int((a & ~mask_sev).sum())
            outside_sel = int((a & ~mask_sel).sum())
            gate_rows.append({
                "baseline": baseline, "L": l,
                "n_recovered_risk_aware": int(a.sum()),
                "n_recovered_severity": int(b.sum()),
                "recovered_sets_identical": bool(np.array_equal(a, b)),
                "symmetric_difference": int((a ^ b).sum()),
                "n_recovered_outside_severity_half": outside_sev,
                "n_recovered_outside_probe_half": outside_sel,
                "frac_recovered_outside_severity_half": float(outside_sev / max(int(a.sum()), 1)),
                "n_masked_severity_half": n_masked,
                "n_masked_identical_item_path": int(same_path),
                "n_pos_in_severity_half": int((mask_sev & (y == 1)).sum()),
                "n_pos_outside_severity_half": int((~mask_sev & (y == 1)).sum()),
                "note": "risk_aware（审全体）vs severity（审前 50% 严重度）：若 sets_identical 且 outside=0，"
                        "说明'可挽回者全部落在高严重度半区'，相等有结构原因；"
                        "n_masked_identical_item_path 说明同一人在两臂走的是同一题序",
            })
            log(f"[{baseline}] L={l}: risk {int(a.sum())} vs sev {int(b.sum())}，"
                f"集合相同={bool(np.array_equal(a, b))}，半区外 {outside_sev}，"
                f"同题序 {same_path}/{n_masked}")

    pd.DataFrame(cmp_rows).to_csv(OUT / "audit_c_contrasts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(gate_rows).to_csv(OUT / "audit_c_gate_structure.csv", index=False,
                                   encoding="utf-8-sig")
    df = pd.DataFrame(cmp_rows)
    key = df[df["contrast"].str.startswith("risk_aware vs random")]
    log("\n定向 vs 普通（risk_aware vs random_review）：")
    log(key[["baseline", "L", "n_a", "n_b", "d_per_1000", "lo", "hi", "p_value"]]
        .to_string(index=False))
    log(f"\n写出 {OUT / 'audit_c_contrasts.csv'}（{len(df)} 行）、"
        f"{OUT / 'audit_c_gate_structure.csv'}（{len(gate_rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
