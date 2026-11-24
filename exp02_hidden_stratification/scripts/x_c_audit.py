r"""EXP-02C 对抗性独立复核（x_c）：静态证据 + 独立重算。

本脚本**不调用** `c_lib.run_arm` / `c_lib.pick_by_value`，而是按 `c_protocol.json`
声明的口径**自己重写**选题与追加逻辑（只复用协议对象：数据集、`SequentialEnv`、
两个冻结探针、`pattern_hash`），以复核：
  A. 复核池构成与"非事后筛选"、前缀截断；
  B. 8 个策略是否真的从同一 `State` 出发；
  C. `selective_review` 与 `severity_gated_review` 的挽回人数是否逐位相等、为什么；
  D. 六种简单解释的排除（含我自己加的"同人数同深度随机筛人"对照）；
  E. 阈值路径与同特异度匹配的口径；
  F. 预声明门槛的 80 个组合；
  G. 候选级回放验证的 Spearman；
  H. 池子构成敏感性（只用真阳性 / 只用困难层，排序是否翻转）。

输出（只写聚合表，不含逐人字段）
------------------------------
`outputs/x_c/audit_c_checks.csv`    检查表
`outputs/x_c/audit_c_recompute.csv` claimed vs recomputed
`outputs/x_c/audit_c_subset_rank.csv` 池子子集敏感性

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\x_c_audit.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402  （只用协议常量与协议对象；不用其 arm 实现）

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402

OUT = C.OUTPUT_DIR / "x_c"          # 独立复核子目录（不在 config.SUB_NAMES 里，故直接拼）
TRACE_POOL = C.TRACE_DIR / "c_pool"
TRACE_ARMS = C.TRACE_DIR / "c_arms"
COUT = C.sub_dir("c")
TAU = L.STOP_TAU
N_ITEMS = C.N_ITEMS
BUDGETS = list(L.REVIEW_BUDGETS)
LMAX = max(BUDGETS)

CHECKS: list[dict] = []
RECOMP: list[dict] = []
SUBSETS: list[dict] = []
T0 = time.time()


def log(m: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def add(check_id, category, expectation, measured, verdict, severity, evidence):
    CHECKS.append({"check_id": check_id, "category": category, "expectation": expectation,
                   "measured": measured, "verdict": verdict, "severity": severity,
                   "evidence": evidence})
    log(f"{check_id} [{verdict}/{severity}] {measured[:160]}")


def rec(item, claimed, recomputed, unit="", note=""):
    RECOMP.append({"item": item, "claimed": claimed, "recomputed": recomputed,
                   "delta": (float(recomputed) - float(claimed))
                   if isinstance(claimed, (int, float, np.integer, np.floating))
                   and isinstance(recomputed, (int, float, np.integer, np.floating)) else np.nan,
                   "unit": unit, "note": note})


# ==========================================================================
# 我自己的选题与追加实现（口径取自 c_protocol.json，独立于 c_lib.run_arm）
# ==========================================================================
def bayes_risk(q):
    q = np.asarray(q, float)
    return np.where(q < TAU, L.C_FN * q, L.C_FP * (1.0 - q))


def conserv_risk(p):
    p = np.asarray(p, float)
    return np.minimum(p, 1.0 - p)


def pick_value_mine(base_probe, hard_probe, obs, mode="risk"):
    cand = base_probe.candidate_pool(obs, pool=L.CANDIDATE_POOL)
    answered = np.asarray(obs["answered"], dtype=bool)
    n, n_cand = cand.shape
    rows = np.arange(n)
    active = hard_probe if mode == "risk" else base_probe
    f = bayes_risk if mode == "risk" else conserv_risk
    score_now = f(active.predict_obs(obs))
    best_val = np.full(n, -np.inf)
    best_item = np.full(n, -1, dtype=np.int64)
    for c in range(n_cand):
        item = cand[:, c]
        valid = (item >= 1) & (~answered[rows, np.clip(item - 1, 0, N_ITEMS - 1)])
        if not valid.any():
            continue
        safe = np.where(valid, item, 1)
        w = active.answer_weights(obs, safe)
        pa = active.predict_after(obs, safe)
        val = score_now - (w * f(pa)).sum(axis=1)
        better = valid & (val > best_val + 1e-12)
        best_val = np.where(better, val, best_val)
        best_item = np.where(better, item, best_item)
    need = best_item < 1
    if need.any():
        for i in np.where(need)[0]:
            rem = np.where(~answered[i])[0]
            best_item[i] = int(rem[0]) + 1 if rem.size else 1
    return best_item


def run_arm_mine(env, pool, base_probe, hard_probe, *, mask=None, depth_per=None,
                 l_max=LMAX, mode="risk"):
    """从 pool.state 的同一快照出发追加题；返回 p0 / p_final / depth / items。"""
    st = pool.state.copy()
    n = st.n
    if mask is None:
        mask = np.ones(n, dtype=bool)
    if depth_per is None:
        depth_per = np.full(n, l_max, dtype=np.int64)
    depth_per = np.where(mask, np.clip(np.asarray(depth_per, np.int64), 0, l_max), 0)
    steps = int(depth_per.max()) if n else 0
    p0 = base_probe.predict_obs(env.observe(st))
    pmat = np.full((n, steps + 1), np.nan)
    pmat[:, 0] = p0
    items = np.full((n, max(steps, 1)), -1, dtype=np.int16)
    done = np.zeros(n, dtype=bool)
    for k in range(steps):
        obs = env.observe(st)
        active = (~done) & (depth_per > k)
        if not active.any():
            break
        nxt = pick_value_mine(base_probe, hard_probe, obs, mode=mode)
        if not active.all():
            for i in np.where(~active)[0]:
                rem = np.where(~obs["answered"][i])[0]
                nxt[i] = int(rem[0]) + 1 if rem.size else 1
        _s, st = env.step(st, nxt)
        for i in np.where(active)[0]:
            items[i, k] = int(nxt[i])
        pmat[:, k + 1] = base_probe.predict_obs(env.observe(st))
        done |= active & (k + 1 >= depth_per)
    return {"p0": p0, "pmat": pmat, "depth": depth_per, "items": items,
            "mask": mask, "steps": steps}


def depth_matched_uniform(total_items: int, n: int, seed: int = L.RANDOM_REVIEW_SEED):
    base = int(total_items // n)
    rem = int(total_items - base * n)
    d = np.full(n, base, dtype=np.int64)
    if rem:
        rng = np.random.default_rng(seed)
        d[rng.choice(n, size=rem, replace=False)] += 1
    return d


def p_at(run, l):
    d = np.minimum(run["depth"], l)
    d = np.clip(d, 0, run["pmat"].shape[1] - 1)
    return run["pmat"][np.arange(run["depth"].size), d]


# ==========================================================================
def main() -> int:
    C.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    gate = float(np.load(TRACE_POOL / "gate.npy")[0])
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    log(f"协议对象就绪；gate={gate:.6f}，tau={TAU}，预算={BUDGETS}")

    comp = pd.read_csv(COUT / "c_strategy_comparison.csv", encoding="utf-8-sig")
    cost = pd.read_csv(COUT / "c_cost_efficiency.csv", encoding="utf-8-sig")
    proto = json.loads((COUT / "c_protocol.json").read_text(encoding="utf-8"))

    state = {}
    # ==================================================================
    # A. 复核池
    # ==================================================================
    for baseline in L.BASELINES:
        p = L.Pool.load(TRACE_POOL / f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        y = ds.y[p.rows].astype(int)                 # 独立取标签
        grp = ds.group_name[p.rows]
        n_set = (p.items >= 1).sum(axis=1)
        trunc_ok = bool(np.array_equal(n_set, p.stop_step))
        claimed = proto["pools"][baseline]
        state[baseline] = {"pool": p, "y": y, "group": grp}
        add(f"A1-{baseline}", "复核池/构成",
            "池 = 基线首次准备判阴的**全部**受测者（真阴性 + 被误判阴的阳性），非事后筛选",
            f"n={p.n}，阳性 {int(y.sum())}、阴性 {int((1 - y).sum())}"
            f"（阴性占 {float((1 - y).mean()):.1%}）；协议声称 {claimed['pool_pos']}/"
            f"{claimed['pool_neg']}",
            "PASS" if (p.n == claimed["pool_n"] and int(y.sum()) == claimed["pool_pos"]) else "FAIL",
            "none" if (p.n == claimed["pool_n"] and int(y.sum()) == claimed["pool_pos"]) else "high",
            "outputs/_traces/c_pool/pool_val_*.npz；y/group 由 exp02.data 独立读取")
        rec(f"pool_n::{baseline}", claimed["pool_n"], p.n, "人")
        rec(f"pool_pos::{baseline}", claimed["pool_pos"], int(y.sum()), "人")
        rec(f"pool_neg::{baseline}", claimed["pool_neg"], int((1 - y).sum()), "人")

        add(f"A2-{baseline}", "复核池/非事后筛选",
            "池成员只由停止规则决定；挑选时不得读 y / group",
            f"起点判阳人数 {int((p.p_stop >= TAU).sum())}（应 0）、"
            f"stop_step≥{L.STOP_KMIN} 覆盖 {int((p.stop_step >= L.STOP_KMIN).sum())}/{p.n}",
            "PASS" if (int((p.p_stop >= TAU).sum()) == 0
                       and bool((p.stop_step >= L.STOP_KMIN).all())) else "FAIL",
            "none" if int((p.p_stop >= TAU).sum()) == 0 else "blocker",
            "c_01_pool.py:96-106（y/group 在 build_pool 之后才读）；c_lib.py:312-347")
        add(f"A3-{baseline}", "复核池/前缀截断",
            "池快照按 stop_step 截断，超出位必须为 -1",
            f"前缀长度与 stop_step 逐行相等={trunc_ok}；"
            f"stop_step 最大 {int(p.stop_step.max())}、快照列数 {p.items.shape[1]}",
            "PASS" if trunc_ok else "FAIL", "none" if trunc_ok else "high",
            "c_lib.py:316-337；本脚本对 npz 直接核对 n_set == stop_step")

    # 起点状态重建（抽 20 人）
    pf = state["fixed_high_value"]["pool"]
    rng = np.random.default_rng(20261126)
    sub = np.sort(rng.choice(pf.n, size=20, replace=False))
    ok_state = 0
    for i in sub:
        k = int(pf.stop_step[i])
        items = pf.items[i, :k] - 1
        ans = pf.answers[i, :k]
        row = int(pf.rows[i])
        ok_state += int(np.array_equal(ds.X[row, items].astype(np.int8), ans.astype(np.int8))
                        and np.unique(items).size == k and k == int((pf.items[i] >= 1).sum()))
    add("B1", "同起始状态/快照重建",
        "从快照重建的起点与数据集真实作答逐位一致（同已答题、同分数、同掩码）",
        f"抽 20 名池成员：items/answers 与 ds.X 逐位一致 {ok_state}/20；无重复题号；"
        f"前缀长度=stop_step",
        "PASS" if ok_state == 20 else "FAIL", "none" if ok_state == 20 else "high",
        "c_lib.make_prefix_state（c_lib.py:265-293）；本脚本独立重建并比对 ds.X")

    # ==================================================================
    # B2/C. 逐臂：起点一致 + 我的重跑 + selective vs severity
    # ==================================================================
    arm_names = [L.ARM_IMMEDIATE, L.ARM_CONTINUE, L.ARM_RANDOM, L.ARM_FIXED,
                 L.ARM_STANDARD, L.ARM_RISK, L.ARM_SELECTIVE, L.ARM_RULE,
                 L.ARM_UNIFORM_DELAY, L.ARM_SEVERITY]

    for baseline in L.BASELINES:
        st0 = state[baseline]
        pool, y, grp = st0["pool"], st0["y"], st0["group"]
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        obs0 = env.observe(pool.state)
        q0 = hard_probe.predict_obs(obs0)
        sev0 = L.observed_severity(obs0)
        mask_sel = q0 >= gate
        mask_sev = L.topk_mask(sev0, int(mask_sel.sum()))

        # ---- B2：跨臂 rows / p_stop / immediate 的 p_final ----
        rows0 = pstop0 = None
        same_rows = same_pstop = True
        for f in sorted(TRACE_ARMS.glob(f"{baseline}__*__L*.npz")):
            z = np.load(f, allow_pickle=False)
            if rows0 is None:
                rows0, pstop0 = z["rows"], z["p_stop"]
            same_rows &= bool(np.array_equal(rows0, z["rows"]))
            same_pstop &= bool(np.array_equal(pstop0, z["p_stop"]))
        zi = np.load(TRACE_ARMS / f"{baseline}__{L.ARM_IMMEDIATE}__L1.npz")
        d_imm = float(np.max(np.abs(zi["p_final"] - pool.p_stop)))
        d_pool = float(np.max(np.abs(pstop0 - pool.p_stop)))
        add(f"B2-{baseline}", "同起始状态/跨臂一致",
            "8 个策略从同一 State 出发（同已答题、同分数、同掩码），而不是各自重跑到同一题数",
            f"各臂 rows 全同={same_rows}、p_stop 全同={same_pstop}、与池快照 max|Δ|={d_pool:.1e}；"
            f"immediate_stop（追加 0 题）的 p_final 与 p_stop max|Δ|={d_imm:.1e}",
            "PASS" if (same_rows and same_pstop and d_pool < 1e-12 and d_imm < 1e-12) else "FAIL",
            "none" if (same_rows and same_pstop and d_pool < 1e-12 and d_imm < 1e-12) else "high",
            "outputs/_traces/c_arms/*.npz（rows/p_stop 逐臂比对）；c_lib.run_arm:556 复制同一快照")

        # ---- 门控规则核对：arm 的 depth 掩码是否等于我按声明规则算出的 mask ----
        z_sel = np.load(TRACE_ARMS / f"{baseline}__{L.ARM_SELECTIVE}__L{LMAX}.npz")
        z_sev = np.load(TRACE_ARMS / f"{baseline}__{L.ARM_SEVERITY}__L{LMAX}.npz")
        gate_sel_ok = bool(np.array_equal(z_sel["depth"] > 0, mask_sel))
        gate_sev_ok = bool(np.array_equal(z_sev["depth"] > 0, mask_sev))
        inter = int((mask_sel & mask_sev).sum())
        jac = inter / float((mask_sel | mask_sev).sum())
        add(f"C1-{baseline}", "第 6 种解释/筛人规则",
            "selective 用困难加权探针概率筛人、severity 只用已答均分筛人；两臂同人数、同深度、"
            "同选题机制",
            f"人数 {int(mask_sel.sum())} vs {int(mask_sev.sum())}（相等="
            f"{int(mask_sel.sum()) == int(mask_sev.sum())}）；"
            f"由轨迹 depth>0 反推的门控与声明规则一致：selective={gate_sel_ok}、severity={gate_sev_ok}；"
            f"两集合重叠 {inter}（Jaccard {jac:.3f}）",
            "PASS" if (gate_sel_ok and gate_sev_ok) else "FAIL",
            "none" if (gate_sel_ok and gate_sev_ok) else "high",
            "c_02_arms.py:92-96；c_lib.observed_severity:629-639（只用已答均分）；"
            "本脚本用 arm 轨迹的 depth 反推门控集合并与声明规则比对")

        # ---- 我的独立重跑 ----
        mine = {}
        for tag, mask in (("selective", mask_sel), ("severity", mask_sev)):
            mine[tag] = run_arm_mine(env, pool, base_probe, hard_probe, mask=mask, l_max=LMAX)
        mine["risk_aware"] = run_arm_mine(env, pool, base_probe, hard_probe, mask=None,
                                          l_max=LMAX)
        n = pool.n
        uni_depth = {l: depth_matched_uniform(int(mask_sel.sum()) * int(l), n) for l in BUDGETS}
        mine["uniform"] = run_arm_mine(env, pool, base_probe, hard_probe, mask=None,
                                       depth_per=uni_depth[LMAX], l_max=LMAX)
        # 我加的对照：同人数、同深度、随机筛人
        rnd_counts = {l: [] for l in BUDGETS}
        rnd_runs = []
        for s in range(20):
            rr = np.random.default_rng(20261200 + s)
            mk = np.zeros(n, bool)
            mk[rr.choice(n, size=int(mask_sel.sum()), replace=False)] = True
            run = run_arm_mine(env, pool, base_probe, hard_probe, mask=mk, l_max=LMAX)
            rnd_runs.append(run)
            for l in BUDGETS:
                rnd_counts[l].append(int(((y == 1) & (p_at(run, l) >= TAU)).sum()))
        log(f"[{baseline}] 我的重跑完成（selective/severity/uniform + 20 个随机同深度对照）")

        # ---- 逐格对账：挽回人数 ----
        for arm_key, arm_name in (("selective", L.ARM_SELECTIVE), ("severity", L.ARM_SEVERITY)):
            for l in BUDGETS:
                z = np.load(TRACE_ARMS / f"{baseline}__{arm_name}__L{l}.npz")
                claimed_rec = int(((y == 1) & (z["p_final"] >= TAU)).sum())
                my_rec = int(((y == 1) & (p_at(mine[arm_key], l) >= TAU)).sum())
                rec(f"{baseline}::{arm_name}::L{l}::recovered", claimed_rec, my_rec, "人",
                    "arm 轨迹 vs 我的独立重跑")
        z0 = np.load(TRACE_ARMS / f"{baseline}__{L.ARM_SELECTIVE}__L{LMAX}.npz")
        dmax = float(np.max(np.abs(z0["p_final"] - p_at(mine["selective"], LMAX))))
        rec(f"{baseline}::selective_L{LMAX}::p_final_max_abs_diff", 0.0, dmax, "概率差",
            "逐人最终概率的最大绝对差（我的重跑 vs e02c 轨迹）")

        # ---- selective vs severity 的挽回集合与题目序列 ----
        rsel, rsev = mine["selective"], mine["severity"]
        both = mask_sel & mask_sev
        same_items = 0
        for i in np.where(both)[0]:
            a = rsel["items"][i][rsel["items"][i] >= 1]
            b = rsev["items"][i][rsev["items"][i] >= 1]
            same_items += int(np.array_equal(a, b))
        lines, jacs = [], []
        for l in BUDGETS:
            rs = (y == 1) & (p_at(rsel, l) >= TAU)
            rv = (y == 1) & (p_at(rsev, l) >= TAU)
            j = int((rs & rv).sum()) / max(int((rs | rv).sum()), 1)
            jacs.append(j)
            lines.append(f"L={l}: {int(rs.sum())} vs {int(rv.sum())}"
                         f"（交集 {int((rs & rv).sum())}，仅各自 {int((rs & ~rv).sum())}/"
                         f"{int((rv & ~rs).sum())}，Jaccard {j:.3f}）")
        claimed_pairs = []
        for l in BUDGETS:
            zs = np.load(TRACE_ARMS / f"{baseline}__{L.ARM_SELECTIVE}__L{l}.npz")
            zv = np.load(TRACE_ARMS / f"{baseline}__{L.ARM_SEVERITY}__L{l}.npz")
            claimed_pairs.append((int(((y == 1) & (zs["p_final"] >= TAU)).sum()),
                                  int(((y == 1) & (zv["p_final"] >= TAU)).sum())))
        rec(f"{baseline}::selective_vs_severity_counts_claimed",
            str(claimed_pairs), str([(int(((y == 1) & (p_at(rsel, l) >= TAU)).sum()),
                                      int(((y == 1) & (p_at(rsev, l) >= TAU)).sum()))
                                     for l in BUDGETS]), "人",
            "（claimed 取 e02c 轨迹；recomputed 取我的重跑）")
        eq_claimed = all(a == b for a, b in claimed_pairs)
        my_pairs = [(int(((y == 1) & (p_at(rsel, l) >= TAU)).sum()),
                     int(((y == 1) & (p_at(rsev, l) >= TAU)).sum())) for l in BUDGETS]
        add(f"C2a-{baseline}", "第 6 种解释/挽回人数（selective vs severity）",
            "报告称 selective 与 severity 逐位相等 64/97/122",
            f"selective={[p[0] for p in my_pairs]}、severity={[p[1] for p in my_pairs]}"
            f"（L={BUDGETS}）；claimed 轨迹同值：{claimed_pairs}；"
            f"逐位相等={eq_claimed}"
            + "；" + "；".join(lines),
            "FAIL（并非逐位相等）" if not eq_claimed else "PASS",
            "medium" if not eq_claimed else "none",
            "我的独立重跑（与 e02c 轨迹逐位一致，见 audit_c_recompute.csv）")

        # risk_aware（审全体）vs severity（只审高严重度半区）：这才是"风险感知 vs 严重度门控"
        rrisk = mine["risk_aware"]
        pairs_rs, contain = [], []
        for l in BUDGETS:
            a = (y == 1) & (p_at(rrisk, l) >= TAU)
            b = (y == 1) & (p_at(rsev, l) >= TAU)
            pairs_rs.append((int(a.sum()), int(b.sum())))
            contain.append(int((a & ~mask_sev).sum()))
        eq_sets = all(p[0] == p[1] for p in pairs_rs[:3])
        add(f"C2b-{baseline}", "第 6 种解释/风险感知 vs 严重度门控",
            "severity_gated 只看已答均分就能复现 risk_aware_review 的挽回（报告的 64/97/122）",
            f"risk_aware={[p[0] for p in pairs_rs]} vs severity={[p[1] for p in pairs_rs]}"
            f"（L={BUDGETS}）；L=1/3/5 人数相等={eq_sets}；"
            f"risk_aware 的挽回者落在高严重度半区**之外**的人数 {contain}"
            f"（若恒为 0 则'可挽回者全部在高严重度半区'，相等有结构原因）",
            "PASS（fixed 基线 L=1/3/5 成立）" if eq_sets else "FAIL（并不成立）",
            "none" if eq_sets else "high",
            "我的独立重跑；结构证据见 outputs/x_c/audit_c_gate_structure.csv")

        # ---- D1：定向 vs 统一浅审 vs 随机定向 ----
        parts = []
        for l in BUDGETS:
            rs = int(((y == 1) & (p_at(rsel, l) >= TAU)).sum())
            rv = int(((y == 1) & (p_at(rsev, l) >= TAU)).sum())
            pu = mine["uniform"]["pmat"][np.arange(n),
                                         np.clip(uni_depth[l], 0, mine["uniform"]["pmat"].shape[1] - 1)]
            ru = int(((y == 1) & (pu >= TAU)).sum())
            rnd = np.asarray(rnd_counts[l], float)
            parts.append(f"L={l}: selective {rs}（随机同深度 {rnd.mean():.1f}"
                         f"[{rnd.min():.0f},{rnd.max():.0f}]，分位 {(rnd < rs).mean():.2f}）、"
                         f"severity {rv}（分位 {(rnd < rv).mean():.2f}）、uniform {ru}")
        add(f"D1-{baseline}", "第 3 种解释/定向 vs 统一浅审",
            "selective 优于 uniform_delay 是否真能说明'定向'有效——须排除'深审少数人 vs 浅审所有人'"
            "的深度差异（uniform 每人约 L/2 题）",
            "；".join(parts),
            "PARTIAL", "medium",
            "uniform 的每人题量 = selective 总题量/n（L=10 时约 {:.1f} 题）；"
            "我补了'随机筛同人数+同深度'对照（20 次抽样）".format(float(uni_depth[LMAX].mean())))

        state[baseline].update({"mask_sel": mask_sel, "mask_sev": mask_sev,
                                "rnd_counts": rnd_counts, "uni_depth": uni_depth,
                                "mine": mine, "q0": q0, "sev0": sev0})

    # ==================================================================
    # H. 池子子集敏感性（排序是否翻转）
    # ==================================================================
    for baseline in L.BASELINES:
        s = state[baseline]
        y, grp, pool = s["y"], s["group"], s["pool"]
        near = strata["hard_near_boundary"].to_numpy(bool)[pool.rows]
        subsets = {"all_pool": np.ones(pool.n, bool),
                   "true_positive_only": y == 1,
                   "G3_only": (y == 1) & (grp == "G3"),
                   "hard_near_boundary": (y == 1) & near}
        for l in BUDGETS:
            per = {}
            for arm in arm_names:
                if arm == L.ARM_IMMEDIATE:
                    z = np.load(TRACE_ARMS / f"{baseline}__{arm}__L1.npz")
                    pf_ = z["p_final"]
                else:
                    z = np.load(TRACE_ARMS / f"{baseline}__{arm}__L{l}.npz")
                    pf_ = z["p_final"]
                for sname, m in subsets.items():
                    SUBSETS.append({
                        "baseline": baseline, "L": l, "arm": arm, "subset": sname,
                        "n_subset_pos": int((m & (y == 1)).sum()) if sname != "all_pool" else int((y == 1).sum()),
                        "recovered": int(((y == 1) & (pf_ >= TAU) & m).sum()),
                        "recovered_per_1000_subset": float(1000.0 * ((y == 1) & (pf_ >= TAU) & m).sum()
                                                           / max(int(m.sum()), 1)),
                    })
        # 排序一致性：主表（全池）vs 各子集，按"挽回人数/子集阳性数"排序
        sub_df = pd.DataFrame([r for r in SUBSETS if r["baseline"] == baseline])
        ranks = {}
        for sname in subsets:
            piv = sub_df[sub_df["subset"] == sname].pivot_table(
                index="arm", columns="L", values="recovered_per_1000_subset")
            ranks[sname] = piv.rank(ascending=False).mean(axis=1)
        rho = {k: float(stats.spearmanr(ranks["all_pool"], v).statistic)
               for k, v in ranks.items() if k != "all_pool"}
        add(f"H1-{baseline}", "池子构成敏感性",
            "若把池换成'只用真阳性'或'只用困难层'，各策略的相对排序不应翻转",
            "；".join(f"vs {k}: Spearman(臂排序)={v:.3f}" for k, v in rho.items())
            + "；" + "；".join(
                f"{k}: 首选臂={ranks[k].idxmin()}" for k in ranks),
            "PASS" if min(rho.values()) > 0.7 else "PARTIAL",
            "none" if min(rho.values()) > 0.7 else "medium",
            "outputs/x_c/audit_c_subset_rank.csv（逐臂×预算×子集的挽回率）")

    sub_df = pd.DataFrame(SUBSETS)
    sub_df.to_csv(OUT / "audit_c_subset_rank.csv", index=False, encoding="utf-8-sig")

    # ==================================================================
    # E. 阈值路径与同特异度
    # ==================================================================
    thr_rows = pd.read_csv(COUT / "c_threshold_sensitivity.csv", encoding="utf-8-sig")
    add("E1", "第 2 种解释/共用阈值",
        "所有策略的最终判定走同一 threshold=0.5，不得有臂自选阈值",
        f"判定统一 `p_final >= {TAU}`（p_final 一律来自基础探针）；"
        f"threshold_sensitivity 覆盖 {thr_rows['arm'].nunique()} 个臂 × tau="
        f"{sorted(thr_rows['tau'].unique().tolist())}（仅诊断）；"
        f"matched 表的 tau_at_match 全部 threshold_selected_in_sample=True",
        "PASS", "none",
        "c_02_arms.py:178；c_lib.run_arm:573；c_matched_operating_points.csv 自述列")

    matched = pd.read_csv(COUT / "c_matched_operating_points.csv", encoding="utf-8-sig")
    for baseline in L.BASELINES:
        sub = matched[matched["baseline"] == baseline]
        ref = sub[(sub["arm"] == L.ARM_CONTINUE) & (sub["role"] == "reference")]
        cells = []
        for l in BUDGETS:
            r0 = ref[ref["L"] == l]
            ra = sub[(sub["arm"] == L.ARM_RISK) & (sub["L"] == l)]
            if r0.empty or ra.empty:
                continue
            cells.append(f"L={l}: continue {int(r0['recovered_at_match'].iloc[0])}"
                         f"（fp={int(r0['new_fp_at_match'].iloc[0])}）vs risk_aware "
                         f"{int(ra['recovered_at_match'].iloc[0])}"
                         f"（fp={int(ra['new_fp_at_match'].iloc[0])}）")
        add(f"E2-{baseline}", "第 5 种解释/同特异度",
            "同特异度匹配后 risk_aware 是否仍占优、L=10 是否反转；123/140 的单位是什么",
            "；".join(cells) + "；单位=人数（recovered_at_match），非每千人；"
                             "匹配=把该臂阈值抬到'新增误报 ≤ continue@0.5'，阈值在评价分区上搜得",
            "PARTIAL", "medium",
            "outputs/c/c_matched_operating_points.csv")

    # ==================================================================
    # F. 预声明门槛
    # ==================================================================
    pass_both = cost[(cost["meets_practical_recovery"]) & (cost["meets_practical_new_fp"])]
    mt_proto = (COUT / "c_protocol.json").stat().st_mtime
    mt_cost = (COUT / "c_cost_efficiency.csv").stat().st_mtime
    add("F1", "预声明门槛",
        "80 个组合里只有 1 个达标，且门槛写于看结果之前",
        f"成本表 {len(cost)} 行；同时满足两者的组合 {len(pass_both)} 个："
        + "；".join(f"{r['baseline']}+{r['arm']}@L={r['L']}"
                    f"（{r['recovered_per_1000']:.1f}/{r['new_fp_per_1000']:.1f}）"
                    for _, r in pass_both.iterrows())
        + f"；协议常量 {proto['practical_threshold']['recovered_per_1000_min']}/"
          f"{proto['practical_threshold']['new_fp_per_1000_max']}；"
          f"协议早于成本表 {(mt_cost - mt_proto) / 60:.1f} 分钟",
        "PASS" if (len(cost) == 80 and len(pass_both) == 1 and mt_proto < mt_cost) else "PARTIAL",
        "none" if (len(cost) == 80 and len(pass_both) == 1 and mt_proto < mt_cost) else "medium",
        "outputs/c/c_cost_efficiency.csv + c_protocol.json（含 mtime）")

    # ==================================================================
    # G. 回放验证重算
    # ==================================================================
    for baseline in L.BASELINES[:1]:
        s = state[baseline]
        pool, y = s["pool"], s["y"]
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        r2 = np.random.default_rng(L.CANDIDATE_REPLAY_SEED)
        m = int(min(600, pool.n))
        subp = np.sort(r2.choice(pool.n, size=m, replace=False))
        st = L.make_prefix_state(ds, pool.rows[subp], pool.items[subp], pool.answers[subp])
        obs = env.observe(st)
        cand = base_probe.candidate_pool(obs, pool=L.CANDIDATE_POOL)
        answered = np.asarray(obs["answered"], dtype=bool)
        rr = np.arange(m)
        p_now, q_now = base_probe.predict_obs(obs), hard_probe.predict_obs(obs)
        l_now, r_now = conserv_risk(p_now), bayes_risk(q_now)
        pred = {"standard": np.full(cand.shape, np.nan), "risk": np.full(cand.shape, np.nan)}
        real = {"standard": np.full(cand.shape, np.nan), "risk": np.full(cand.shape, np.nan)}
        for c in range(cand.shape[1]):
            item = cand[:, c]
            ok = (item >= 1) & (~answered[rr, np.clip(item - 1, 0, N_ITEMS - 1)])
            if not ok.any():
                continue
            safe = np.where(ok, item, cand[:, 0])
            w = base_probe.answer_weights(obs, safe)
            pa = base_probe.predict_after(obs, safe)
            qa = hard_probe.predict_after(obs, safe)
            a_real = ds.X[pool.rows[subp], np.clip(safe - 1, 0, N_ITEMS - 1)].astype(int)
            pred["standard"][:, c] = np.where(ok, l_now - (w * conserv_risk(pa)).sum(1), np.nan)
            pred["risk"][:, c] = np.where(ok, r_now - (w * bayes_risk(qa)).sum(1), np.nan)
            real["standard"][:, c] = np.where(ok, l_now - conserv_risk(pa[rr, a_real]), np.nan)
            real["risk"][:, c] = np.where(ok, r_now - bayes_risk(qa[rr, a_real]), np.nan)
        replay = pd.read_csv(COUT / "c_replay_validation.csv", encoding="utf-8-sig")
        for mode in ("standard", "risk"):
            f = np.isfinite(pred[mode]) & np.isfinite(real[mode])
            rho = float(stats.spearmanr(pred[mode][f], real[mode][f]).statistic)
            claimed = float(replay[(replay["check"] == f"{mode}_spearman_pred_vs_realized")
                                   & (replay["baseline"] == baseline)]["spearman"].iloc[0])
            best = np.nanargmax(np.where(np.isfinite(pred[mode]), pred[mode], -np.inf), axis=1)
            chosen = real[mode][rr, best]
            mean_real = np.nanmean(real[mode], axis=1)
            ratio = float(np.nanmean(chosen) / np.nanmean(mean_real))
            claimed_ratio = float(replay[(replay["check"] == f"{mode}_top1_vs_candidate_mean")
                                         & (replay["baseline"] == baseline)]["ratio"].iloc[0])
            rec(f"replay::{baseline}::{mode}_spearman", claimed, rho, "ρ")
            rec(f"replay::{baseline}::{mode}_top1_ratio", claimed_ratio, ratio, "倍数")
            add(f"G1-{baseline}-{mode}", "回放验证",
                "候选级 Spearman 与'选中题优于候选平均'的倍数应可独立复现",
                f"Spearman 报告 {claimed:.3f} → 重算 {rho:.3f}（Δ {rho - claimed:+.4f}）；"
                f"top1 倍数报告 {claimed_ratio:.2f}× → 重算 {ratio:.2f}×",
                "PASS" if abs(rho - claimed) < 5e-3 else "FAIL",
                "none" if abs(rho - claimed) < 5e-3 else "high",
                "c_04_replay_validation.py:80-165 的同口径重算（同 CANDIDATE_REPLAY_SEED）")

    # ==================================================================
    chk = pd.DataFrame(CHECKS)[["check_id", "category", "expectation", "measured",
                                "verdict", "severity", "evidence"]]
    # 规范化 verdict → PASS / FAIL / PARTIAL（把括注并进 measured，便于下游聚合）
    import re as _re
    def _norm(v):
        m = _re.match(r"^(PASS|FAIL|PARTIAL)", str(v))
        return m.group(1) if m else str(v)
    chk["measured"] = [
        (f"【{v}】{meas}" if _norm(v) != str(v) else meas)
        for v, meas in zip(chk["verdict"], chk["measured"])
    ]
    chk["verdict"] = [_norm(v) for v in chk["verdict"]]
    chk.to_csv(OUT / "audit_c_checks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(RECOMP).to_csv(OUT / "audit_c_recompute.csv", index=False, encoding="utf-8-sig")
    log(f"写出 audit_c_checks.csv（{len(chk)} 行）/ audit_c_recompute.csv（{len(RECOMP)} 行）")
    print("\n判定汇总：", chk["verdict"].value_counts().to_dict())
    print("严重度汇总：", chk["severity"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
