r"""EXP-02C 判阴前定向复核：共享实现（预声明常量 + 复核池 + 8 策略 + 指标）。

规范依据：`RESEARCH_SPEC_ROUND2.md` 2.9（判阴前定向复核）、2.3（环境接口）、
2.5（基线）、2.6（开发/评价分离）、0.4（证据标准）、0.6（命名规范）。

本文件只放**实现**，不放结论。所有预声明常量写在这里，实验脚本不得在看完结果后修改；
任何偏离必须写进 `outputs/c/deviations.md`。

预声明（写于看结果之前）
------------------------
停止规则（两个基线共用，保证"首次准备判阴"的时点可比）
    ``stop and judge negative``: 在第 k 步首次满足 ``p_k < STOP_TAU`` 且 ``k >= STOP_KMIN``；
    上限 ``STOP_KMAX``。``p`` 来自共享的基础探针（train-only 拟合）。
复核池
    **所有**首次触发上述规则的受测者（真阴性 + 被错误判阴的阳性），一个不漏；
    真实标签只用于事后统计。
共享判定（关键对照 #2 / #4）
    所有策略的最终判定都用**同一个**基础探针 + **同一个**阈值 ``STOP_TAU``；
    各策略只改变"接下来问什么/是否继续问"，不换分类器、不降阈值。
追加预算
    ``REVIEW_BUDGETS = (1, 3, 5, 10)``：同一追加题量下比较选题内容。
成本口径
    ``C_FN = 1.0`` / ``C_FP = 0.2``（``risk_aware_review`` 的期望漏报代价权重，
    预声明，事后再调即偏离）。
实际意义门槛
    ``PRACTICAL_RECOVERY_PER_1000 = 10`` 且 ``PRACTICAL_NEW_FP_PER_1000 = 5``：
    以**进入复核池者**为分母，每 1000 人挽回 ≥10 例漏报且新增误报 ≤5 例，才称"有实际价值"。
候选池
    ``CANDIDATE_POOL = 20``（按与已答题的互信息和排序，与 p3c 的 CANDIDATE_POOL 同构）。
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
for _p in (str(EXP02_ROOT / "src"), str(REPO_ROOT / "exp01_intrinsic" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp02 import config as C                    # noqa: E402
from exp02 import data as D                      # noqa: E402
from exp02 import env as E                       # noqa: E402
from exp02 import evaluate as V                  # noqa: E402
from exp02 import policies as P                  # noqa: E402
from exp02 import probe as Q                     # noqa: E402

# ==========================================================================
# 预声明常量（看结果之前写定）
# ==========================================================================
STOP_TAU = 0.5            # 判阴阈值（同时是最终判定阈值；所有策略共用）
STOP_KMIN = 5             # 允许早停的最少题量
STOP_KMAX = 40            # 单次测评上限
REVIEW_BUDGETS = tuple(C.BUDGETS_L)          # (1, 3, 5, 10)
REVIEW_LMAX = max(REVIEW_BUDGETS)

INFO_SCOPE = V.INFO_SCOPE_ANSWERED_K   # 本实验所有分数只用到已答信息（可部署口径）

C_FN = 1.0                # 漏报代价（risk_aware 的期望损失权重）
C_FP = 0.2                # 误报代价（同上）

HARD_WEIGHT = 3.0         # 困难阳性（G3/G5/G6/G7）加权
NEAR_WEIGHT = 4.0         # 贴线困难阳性（flip_distance<=4）额外加权
PROBE_C_REG = 0.5
PROBE_DRAWS = 2
CANDIDATE_POOL = 20       # 复核选题的候选池大小

SELECTIVE_GATE_FRACTION = 0.5    # selective_review 的目标复核比例（g 在 calib 上取 q 分位数）
FIXED_REVIEW_LOW_TOTAL_Q = 0.60  # fixed_review：训练集 total 最低 60% 的"看起来阴性"区间

PRACTICAL_RECOVERY_PER_1000 = 10.0
PRACTICAL_NEW_FP_PER_1000 = 5.0

SEED = C.SPLIT_SEED
RANDOM_REVIEW_SEED = 20261124
CANDIDATE_REPLAY_SEED = 20261125

BASELINES = (C.FIXED_HIGH_VALUE, C.DYNAMIC_GREEDY)
PRIMARY_BASELINE = C.FIXED_HIGH_VALUE

# 规范 2.9 的 8 个策略 + 1 个混杂对照臂（uniform_delay，关键对照 #3）
ARM_IMMEDIATE = C.REVIEW_IMMEDIATE_STOP
ARM_CONTINUE = C.REVIEW_CONTINUE_ORIGINAL
ARM_RANDOM = C.REVIEW_RANDOM
ARM_FIXED = C.REVIEW_FIXED
ARM_STANDARD = C.REVIEW_STANDARD_GREEDY
ARM_RISK = C.REVIEW_RISK_AWARE
ARM_SELECTIVE = C.REVIEW_SELECTIVE
ARM_RULE = C.REVIEW_RULE_AWARE
ARM_UNIFORM_DELAY = "uniform_delay"          # 对照臂：全员统一延迟停止（不筛选人群）
ARM_SEVERITY = "severity_gated_review"       # 对照臂：只按"已答部分的严重度"筛人（第 6 种解释）

ARMS_MAIN = (ARM_IMMEDIATE, ARM_CONTINUE, ARM_RANDOM, ARM_FIXED,
             ARM_STANDARD, ARM_RISK, ARM_SELECTIVE, ARM_RULE)
CONFOUND_ARMS = (ARM_UNIFORM_DELAY, ARM_SEVERITY)
ARMS_ALL = ARMS_MAIN + CONFOUND_ARMS
ARM_LABELS_ZH = {
    ARM_IMMEDIATE: "保持原判（不再提问）",
    ARM_CONTINUE: "按原基线策略继续作答",
    ARM_RANDOM: "随机追加未答题",
    ARM_FIXED: "训练期确定的统一复核题序",
    ARM_STANDARD: "总体分类收益贪心（单步期望风险下降）",
    ARM_RISK: "困难阳性加权风险贪心（期望漏报代价下降）",
    ARM_SELECTIVE: "风险门槛筛选 + 风险贪心（自定题量）",
    ARM_RULE: "规则参照（因子映射轮转，单独报告）",
    ARM_UNIFORM_DELAY: "对照臂：同选题机制(困难加权贪心)、不筛选人群、同总追加题量",
    ARM_SEVERITY: "对照臂：只按已答部分的严重度(均分)筛人，同选题机制/同深度/同人数",
}
ARM_ROUTE = {
    ARM_IMMEDIATE: "n/a",
    ARM_CONTINUE: "pure_data",
    ARM_RANDOM: "pure_data",
    ARM_FIXED: "pure_data(train-time aggregate)",
    ARM_STANDARD: "pure_data",
    ARM_RISK: "pure_data_inference + rule_derived_training_weights",
    ARM_SELECTIVE: "pure_data_inference + rule_derived_training_weights",
    ARM_RULE: "rule_informed",
    ARM_UNIFORM_DELAY: "pure_data_inference + rule_derived_training_weights",
    ARM_SEVERITY: "pure_data(only observed severity)",
}


# ==========================================================================
# 数据与探针
# ==========================================================================
def load_dataset() -> D.Dataset:
    C.ensure_dirs()
    return D.get_dataset()


def build_base_probe(ds: D.Dataset) -> Q.MaskedProbe:
    """基础探针：train-only、无权重（所有策略共享的判定分类器）。"""
    return Q.MaskedProbe.fit(
        ds, np.where(ds.split == "train")[0], seed=SEED,
        C_reg=PROBE_C_REG, n_draws=PROBE_DRAWS, with_tables=True, split="train",
    )


def hard_weights(ds: D.Dataset, strata: pd.DataFrame | None = None) -> np.ndarray:
    """训练期样本权重：1 + HARD_WEIGHT*hard_positive + NEAR_WEIGHT*hard_near_boundary。

    只用于**训练**（规范 2.4 允许，但必须单独标注）；推理期只用已答信息。
    """
    df = D.build_strata(ds) if strata is None else strata
    hard = df["hard_positive"].to_numpy(dtype=bool)
    near = df["hard_near_boundary"].to_numpy(dtype=bool)
    return 1.0 + HARD_WEIGHT * hard.astype(float) + NEAR_WEIGHT * near.astype(float)


def fit_weighted_probe(
    ds: D.Dataset,
    ids: np.ndarray,
    weights: np.ndarray,
    *,
    seed: int = SEED,
    C_reg: float = PROBE_C_REG,
    n_draws: int = PROBE_DRAWS,
    mask_levels=Q.DEFAULT_MASK_LEVELS,
) -> Q.MaskedProbe:
    """与 `MaskedProbe.fit` 完全同构（同特征、同正则、同掩码方案、同训练行），
    唯一差别是 `sample_weight`——这就是关键对照 #4（容量/训练预算）的证据。"""
    from p3c.orders import AssociationTables

    ids = np.asarray(ids, dtype=np.int64)
    if not bool(np.all(ds.split[ids] == "train")):
        raise PermissionError("探针只能用训练集拟合（规范 2.6）")
    X = ds.X[ids].astype(float)
    y = ds.y[ids].astype(int)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != ids.size:
        raise ValueError("权重长度与训练行数不一致")
    rng = np.random.default_rng(seed)
    blocks, targets, wblocks = [], [], []
    for _ in range(n_draws):
        blocks.append(Q.encode_z(Q.mask_rows(X, rng, mask_levels)))
        targets.append(y)
        wblocks.append(w)
    Xf = sparse.vstack(blocks, format="csr")
    yy = np.concatenate(targets)
    ww = np.concatenate(wblocks)
    clf = LogisticRegression(C=C_reg, max_iter=2000, solver="lbfgs", random_state=seed)
    clf.fit(Xf, yy, sample_weight=ww)
    return Q.MaskedProbe(
        model=clf, C_reg=C_reg, seed=seed, n_draws=n_draws,
        mask_levels=tuple(mask_levels), tables=AssociationTables(ds.X[ids]),
        meta={
            "n_train": int(ids.size), "n_features": int(Xf.shape[1]),
            "model": "logit_weighted", "n_draws": int(n_draws), "C_reg": float(C_reg),
            "weight_rule": f"1 + {HARD_WEIGHT}*hard_positive + {NEAR_WEIGHT}*hard_near_boundary",
        },
    )


def build_hard_probe(ds: D.Dataset, strata: pd.DataFrame | None = None) -> Q.MaskedProbe:
    ids = np.where(ds.split == "train")[0]
    w = hard_weights(ds, strata)[ids]
    return fit_weighted_probe(ds, ids, w)


# ==========================================================================
# 基线 + 早停 → 复核池
# ==========================================================================
def stop_fn_negative(obs: dict, p) -> tuple[np.ndarray, np.ndarray]:
    """首次准备判阴：k>=STOP_KMIN 且 p<STOP_TAU。"""
    if p is None:
        raise ValueError("stop_fn_negative 需要概率（probe 必须传入 run_batch）")
    k = np.asarray(obs["n_asked"], dtype=np.float64)
    s = (np.asarray(p, dtype=float) < STOP_TAU) & (k >= STOP_KMIN)
    return s, np.array(["early_negative"], dtype=object)


@dataclass
class Pool:
    """复核池：所有首次准备判阴的受测者 + 其完整当前状态。"""

    baseline: str
    rows: np.ndarray               # (n,) 数据集行号（不是 record_id）
    stop_step: np.ndarray          # (n,) 首次判阴时的已答题量
    items: np.ndarray              # (n, kmax) 1-based，无效位 -1
    answers: np.ndarray            # (n, kmax) 0..4，无效位 -1
    p_stop: np.ndarray             # (n,) 判阴时刻的基础探针概率
    state: E.State                 # 快照状态（所有策略从它出发）
    p_path: np.ndarray             # (n, kmax+1) 基线过程的概率轨迹（到停题为止）
    universe: np.ndarray = field(default=None)   # (m,) 该基线跑过的全部受测者行号

    @property
    def n(self) -> int:
        return int(self.rows.size)

    def save(self, path) -> Path:
        p = C.assert_private_path(path)
        np.savez_compressed(
            p, baseline=self.baseline, rows=self.rows, stop_step=self.stop_step,
            items=self.items, answers=self.answers, p_stop=self.p_stop,
            p_path=self.p_path, universe=self.universe,
            kmax=self.items.shape[1],
        )
        return p

    @classmethod
    def load(cls, path, ds: D.Dataset) -> "Pool":
        z = np.load(Path(path), allow_pickle=False)
        items = z["items"]
        answers = z["answers"]
        rows = z["rows"]
        st = make_prefix_state(ds, rows, items, answers)
        return cls(
            baseline=str(z["baseline"]), rows=rows, stop_step=z["stop_step"],
            items=items, answers=answers, p_stop=z["p_stop"], state=st,
            p_path=z["p_path"], universe=z["universe"],
        )


def make_prefix_state(
    ds: D.Dataset, rows: np.ndarray, items: np.ndarray, answers: np.ndarray
) -> E.State:
    """按每条前缀构造 State（-1 位视为未答）。**不调用 env.step**，避免污染未答位。"""
    rows = np.asarray(rows, dtype=np.int64)
    items = np.asarray(items, dtype=np.int64)
    answers = np.asarray(answers, dtype=np.int64)
    n = rows.size
    if items.shape[0] != n or answers.shape != items.shape:
        raise ValueError("items/answers 形状与 rows 不一致")
    scores = np.full((n, C.N_ITEMS), np.nan, dtype=float)
    answered = np.zeros((n, C.N_ITEMS), dtype=bool)
    order = np.full((n, C.N_ITEMS), -1, dtype=np.int16)
    n_asked = np.zeros(n, dtype=np.int16)
    for i in range(n):
        k = int((items[i] >= 1).sum())
        if k != int((answers[i][:k] >= 0).sum()):
            raise ValueError(f"第 {i} 行答案长度与前缀不一致")
        idx = items[i, :k] - 1
        if np.unique(idx).size != k:
            raise ValueError(f"第 {i} 行前缀有重复题号")
        scores[i, idx] = answers[i, :k].astype(float)
        answered[i, idx] = True
        order[i, :k] = items[i, :k].astype(np.int16)
        n_asked[i] = k
    return E.State(
        idx=rows.copy(), scores=scores, answered=answered, order=order,
        n_asked=n_asked, _truth=ds.X[rows].astype(np.int8),
    )


def run_baseline(
    env: E.SequentialEnv,
    ids: np.ndarray,
    policy,
    probe: Q.MaskedProbe,
    *,
    k_max: int = STOP_KMAX,
) -> E.BatchResult:
    return E.run_batch(
        env, ids, policy, k_max=k_max, probe=probe, threshold=STOP_TAU,
        stop_fn=stop_fn_negative,
        meta={"stop_tau": STOP_TAU, "stop_kmin": STOP_KMIN,
              "policy": getattr(policy, "name", "?")},
    )


def build_pool(ds: D.Dataset, env: E.SequentialEnv, ids: np.ndarray, baseline: str,
               probe: Q.MaskedProbe) -> tuple[Pool, E.BatchResult]:
    """跑基线 + 早停，返回复核池（**所有**首次判阴者）。

    注意：`run_batch` 在受测者停止后仍在后台继续提问（回放无成本），所以
    `res.items` / `res.answers` / `res.p` 里已经含**停止之后**的内容。必须按
    `stop_step` 截断，只保留"首次判阴时刻"的前缀——这决定了"同一起始状态"到底是什么。
    """
    policy = P.build(baseline, ds=ds, probe=probe, seed=SEED)
    res = run_baseline(env, ids, policy, probe)
    got = np.asarray(res.stop_reason, dtype=object) == "early_negative"
    rows_pos = np.where(got)[0]
    kmax = res.items.shape[1]
    m = rows_pos.size
    items = np.full((m, kmax), -1, dtype=np.int16)
    answers = np.full((m, kmax), -1, dtype=np.int8)
    p_path = np.full((m, kmax + 1), np.nan, dtype=float)
    for a, i in enumerate(rows_pos):
        k = int(res.stop_step[i])
        items[a, :k] = res.items[i, :k]
        answers[a, :k] = res.answers[i, :k]
        p_path[a, :k + 1] = res.p[i, :k + 1]
    rows = res.ids[rows_pos]
    stop_step = res.stop_step[rows_pos]
    p_stop = res.p[rows_pos, stop_step]
    st = make_prefix_state(ds, rows, items, answers)
    # 自检：重建的前缀状态在基础探针下必须与停止时刻的概率一致
    p_rebuilt = probe.predict_obs(env.observe(st))
    dmax = float(np.max(np.abs(p_rebuilt - p_stop)))
    if dmax > 1e-9:
        raise AssertionError(f"{baseline}: 前缀状态重建后概率偏差 {dmax:.3e}（截断有误）")
    pool = Pool(
        baseline=baseline, rows=rows, stop_step=stop_step, items=items, answers=answers,
        p_stop=p_stop, state=st, p_path=p_path, universe=res.ids.copy(),
    )
    return pool, res


# ==========================================================================
# 选题（唯一的"接下来问什么"实现；所有策略共用同一套底层原语）
# ==========================================================================
def _risk(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.minimum(p, 1.0 - p)


def _bayes_risk(q: np.ndarray, tau: float = STOP_TAU) -> np.ndarray:
    """期望漏报/误报代价：q<tau 判阴 → C_FN*q；q>=tau 判阳 → C_FP*(1-q)。"""
    q = np.asarray(q, dtype=float)
    return np.where(q < tau, C_FN * q, C_FP * (1.0 - q))


def pick_random(obs: dict, rng: np.random.Generator) -> np.ndarray:
    answered = np.asarray(obs["answered"], dtype=bool)
    n, p = answered.shape
    u = rng.random((n, p))
    u[answered] = 2.0
    return (np.argmin(u, axis=1) + 1).astype(np.int64)


def pick_first_unanswered_in_order(order: np.ndarray, obs: dict) -> np.ndarray:
    """按给定固定复核题序，取每人"该顺序里第一道还没问过的题"。"""
    answered = np.asarray(obs["answered"], dtype=bool)
    seq = np.asarray(order, dtype=np.int64)
    mat = answered[:, seq - 1]
    first = np.argmax(~mat, axis=1)
    out = seq[first].astype(np.int64)
    full = mat.all(axis=1)
    if full.any():                                    # 极少数已答满
        for i in np.where(full)[0]:
            rem = np.where(~answered[i])[0]
            out[i] = int(rem[0]) + 1 if rem.size else 1
    return out


def pick_by_value(probe: Q.MaskedProbe, obs: dict, *, mode: str,
                  pool: int | None = CANDIDATE_POOL,
                  risk_probe: Q.MaskedProbe | None = None) -> tuple[np.ndarray, np.ndarray]:
    """按单步期望收益选一道未答题。

    mode='standard' : 基础探针的期望风险下降  L(p) - E_v[L(p_after)]
    mode='risk'     : 困难加权探针的期望漏报代价下降  R(q) - E_v[R(q_after)]
    两者**共用**候选池、作答分布近似（AssociationTables）、候选枚举数与计算量。
    返回 (item (n,), predicted_value (n,))。
    """
    cand = probe.candidate_pool(obs, pool=pool)
    n, n_cand = cand.shape
    rows = np.arange(n)
    answered = np.asarray(obs["answered"], dtype=bool)
    if mode == "standard":
        active = probe
    elif mode == "risk":
        active = risk_probe if risk_probe is not None else probe
    else:
        raise ValueError(f"unknown mode: {mode}")

    if mode == "standard":
        score_now = _risk(active.predict_obs(obs))
    else:
        score_now = _bayes_risk(active.predict_obs(obs))

    best_val = np.full(n, -np.inf)
    best_item = np.full(n, -1, dtype=np.int64)
    for c in range(n_cand):
        item = cand[:, c]
        valid = (item >= 1) & (~answered[rows, np.clip(item - 1, 0, C.N_ITEMS - 1)])
        if not valid.any():
            continue
        safe = np.where(valid, item, 1)
        w = active.answer_weights(obs, safe)
        pa = active.predict_after(obs, safe)
        if mode == "standard":
            exp_after = (w * _risk(pa)).sum(axis=1)
        else:
            exp_after = (w * _bayes_risk(pa)).sum(axis=1)
        val = score_now - exp_after
        better = valid & (val > best_val + 1e-12)
        best_val = np.where(better, val, best_val)
        best_item = np.where(better, item, best_item)
    need = best_item < 1
    if need.any():
        for i in np.where(need)[0]:
            rem = np.where(~answered[i])[0]
            if rem.size == 0:
                raise RuntimeError("已答满 90 题")
            best_item[i] = int(rem[0]) + 1
    best_val = np.where(np.isfinite(best_val), best_val, 0.0)
    return best_item, best_val


FACTOR_ITEM_IDX = [(name, np.asarray(D.FACTOR_ITEMS[name]) - 1) for name in D.MAIN_FACTORS]


def pick_rule_aware(obs: dict) -> np.ndarray:
    """规则参照：只在**已答**上算各因子当前均分，向当前最高因子补题（因子内题号升序）。

    用到了因子归属（规则知情路线），不得混入纯数据驱动结果（规范 0.6）。
    """
    answered = np.asarray(obs["answered"], dtype=bool)
    scores = np.nan_to_num(np.asarray(obs["scores"], dtype=float), nan=0.0)
    n = answered.shape[0]
    nf = len(FACTOR_ITEM_IDX)
    means = np.zeros((n, nf))
    for j, (_, idx) in enumerate(FACTOR_ITEM_IDX):
        a = answered[:, idx]
        cnt = a.sum(axis=1)
        s = np.where(a, scores[:, idx], 0.0).sum(axis=1)
        means[:, j] = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
    order_f = np.argsort(-means, axis=1, kind="stable")
    out = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        done = False
        for j in order_f[i]:
            cand = FACTOR_ITEM_IDX[int(j)][1]
            rem = cand[~answered[i, cand]]
            if rem.size:
                out[i] = int(rem[0]) + 1
                done = True
                break
        if not done:
            rem = np.where(~answered[i])[0]
            out[i] = int(rem[0]) + 1 if rem.size else 1
    return out


def build_fixed_review_order(ds: D.Dataset) -> tuple[np.ndarray, dict]:
    """训练期一次性生成的**统一**复核题序（train-only）。

    定义：在训练集 `total` 分数最低 `FIXED_REVIEW_LOW_TOTAL_Q` 比例的"看起来阴性"区间里
    计算单题 AUC（朝向正类），降序即复核题序。理由：复核池成员全是**被判阴**的人，
    整体单题 AUC（`fixed_high_value`）优化的是全体区分度，不一定优化"低分区里谁其实阳性"。
    这是训练期聚合信息（total），推理期不使用；与 `fixed_high_value` 的重叠会一并报告。
    """
    from exp01.stats import auc_score

    ids = np.where(ds.split == "train")[0]
    if not bool(np.all(ds.split[ids] == "train")):
        raise PermissionError("fixed_review 只能用训练集生成")
    tot = ds.total[ids].astype(float)
    thr = float(np.quantile(tot, FIXED_REVIEW_LOW_TOTAL_Q))
    sub = ids[tot <= thr]
    X, y = ds.X[sub], ds.y[sub]
    aucs = np.asarray([auc_score(X[:, j], y) for j in range(X.shape[1])], dtype=float)
    score = np.where(np.isfinite(aucs), np.maximum(aucs, 1.0 - aucs), 0.5)
    rank = np.argsort(-score, kind="stable") + 1
    prov = {
        "order_name": "fixed_review",
        "built_from": "train",
        "n_train": int(ids.size),
        "n_stratum": int(sub.size),
        "total_quantile": FIXED_REVIEW_LOW_TOTAL_Q,
        "total_threshold": thr,
        "stratum_positive_rate": float(y.mean()),
        "first10": [int(v) for v in rank[:10]],
        "no_val_test_used": True,
    }
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (C.CACHE_DIR / "c_fixed_review_order.json").write_text(
        json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rank.astype(np.int64), prov


# ==========================================================================
# 单臂运行：从同一份快照出发追加 ≤L 题
# ==========================================================================
@dataclass
class ArmRun:
    arm: str
    baseline: str
    pool_n: int
    depth: np.ndarray            # (n,) 每个受测者实际追加题量（≤ l_max）
    items: np.ndarray            # (n, l_max) 1-based，未用到 -1
    answers: np.ndarray          # (n, l_max)
    p: np.ndarray                # (n, l_max+1) 基础探针概率（含起点 p0）
    pred_value: np.ndarray       # (n, l_max) 模型预计的单步收益（random/immediate 为 NaN）
    l_max: int = REVIEW_LMAX

    def p_at(self, l: int) -> np.ndarray:
        d = np.minimum(self.depth, l)
        return self.p[np.arange(self.pool_n), d]


def run_arm(
    ds: D.Dataset,
    env: E.SequentialEnv,
    pool: Pool,
    base_probe: Q.MaskedProbe,
    hard_probe: Q.MaskedProbe,
    arm: str,
    *,
    l_max: int = REVIEW_LMAX,
    fixed_order: np.ndarray | None = None,
    base_policy_factory=None,
    rng: np.random.Generator | None = None,
    mask: np.ndarray | None = None,          # (n,) bool：本臂要审的人（selective 用）
    depth_override: np.ndarray | None = None,  # (n,) int：每人固定追加题量（uniform_delay 用）
) -> ArmRun:
    """把 `pool` 的快照复制一份，按 `arm` 追加题并记录每步的基础探针概率。

    - `mask`：只有 True 的人被提问（其余保持原判），用于 `selective_review`。
    - `depth_override`：每人追加题量（用于同预算的 `uniform_delay`）。
    两者都不改变"同一起始状态、同一最终判定分类器/阈值"。
    """
    st = pool.state.copy()
    n = st.n
    if mask is None:
        mask = np.ones(n, dtype=bool)
    if depth_override is None:
        depth_per = np.full(n, l_max, dtype=np.int64)
    else:
        depth_per = np.asarray(depth_override, dtype=np.int64)
    depth_per = np.where(mask, np.clip(depth_per, 0, l_max), 0)   # 未筛选者 0 题
    if arm == ARM_IMMEDIATE:                                     # 保持原判：追加 0 题
        depth_per = np.zeros(n, dtype=np.int64)
    steps = int(depth_per.max()) if n else 0

    rng = rng if rng is not None else np.random.default_rng(RANDOM_REVIEW_SEED)
    items = np.full((n, l_max), -1, dtype=np.int16)
    answers = np.full((n, l_max), -1, dtype=np.int8)
    pmat = np.full((n, l_max + 1), np.nan, dtype=float)
    pmat[:, 0] = base_probe.predict_obs(env.observe(st))
    predval = np.full((n, l_max), np.nan, dtype=float)
    done = np.zeros(n, dtype=bool)          # 已达各自追加深度

    for k in range(steps):
        if done.all():
            break
        obs = env.observe(st)
        active = (~done) & (depth_per > k)
        if not active.any():
            break
        nxt = np.ones(n, dtype=np.int64)
        val = np.full(n, np.nan)
        if arm == ARM_RANDOM:
            nxt = pick_random(obs, rng)
        elif arm == ARM_FIXED:
            nxt = pick_first_unanswered_in_order(fixed_order, obs)
        elif arm == ARM_STANDARD:
            nxt, val = pick_by_value(base_probe, obs, mode="standard")
        elif arm in (ARM_RISK, ARM_SELECTIVE, ARM_UNIFORM_DELAY, ARM_SEVERITY):
            nxt, val = pick_by_value(base_probe, obs, mode="risk", risk_probe=hard_probe)
        elif arm == ARM_RULE:
            nxt = pick_rule_aware(obs)
        elif arm == ARM_CONTINUE:
            nxt = np.asarray(base_policy_factory().next_item(obs)).ravel()
        else:
            raise ValueError(f"unknown arm: {arm}")
        # 不活跃的行：问一道它还没答过的题（不影响其记录，只为满足 step 的同批要求）
        if not active.all():
            for i in np.where(~active)[0]:
                rem = np.where(~obs["answered"][i])[0]
                nxt[i] = int(rem[0]) + 1 if rem.size else 1
        scores, st = env.step(st, nxt)
        for i in np.where(active)[0]:
            items[i, k] = int(nxt[i])
            answers[i, k] = int(scores[i])
            predval[i, k] = val[i]
        pmat[:, k + 1] = base_probe.predict_obs(env.observe(st))
        done |= active & (k + 1 >= depth_per)

    return ArmRun(
        arm=arm, baseline=pool.baseline, pool_n=n, depth=depth_per,
        items=items, answers=answers, p=pmat, pred_value=predval, l_max=l_max,
    )


def arm_catalog() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "arm": a, "label_zh": ARM_LABELS_ZH[a], "route": ARM_ROUTE[a],
            "role": "confound_arm" if a in CONFOUND_ARMS else "strategy",
        }
        for a in ARMS_ALL
    ])


def observed_severity(obs: dict) -> np.ndarray:
    """**只用已答信息**的严重度：已答题目的均分（0..4，未答不计）。

    这是第 6 种简单解释的对照量（"性能提升只是因为它其实在按严重度选/筛"）：
    完全不用探针、不用因子、不用未答信息。
    """
    answered = np.asarray(obs["answered"], dtype=bool)
    scores = np.nan_to_num(np.asarray(obs["scores"], dtype=float), nan=0.0)
    cnt = answered.sum(axis=1)
    tot = np.where(answered, scores, 0.0).sum(axis=1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)


def topk_mask(score: np.ndarray, k: int) -> np.ndarray:
    """取分数最高的 k 人（并列时按行号稳定排序，可复现）。"""
    score = np.asarray(score, dtype=float).ravel()
    n = score.size
    k = int(min(max(k, 0), n))
    out = np.zeros(n, dtype=bool)
    if k == 0:
        return out
    order = np.argsort(-score, kind="stable")
    out[order[:k]] = True
    return out


# ==========================================================================
# 指标
# ==========================================================================
def per_subject_table(env: E.SequentialEnv, pool: Pool, strata: pd.DataFrame,
                      run: ArmRun, l: int) -> pd.DataFrame:
    """**内部使用**：逐人表（含 pattern_hash，禁止入库，只写 _traces）。"""
    post = env.post_hoc(pool.state)
    p = run.p_at(l)
    y = np.asarray(post["y"], dtype=int)
    pred = (p >= STOP_TAU).astype(int)
    return pd.DataFrame({
        "pattern_hash": post["pattern_hash"],
        "group": post["group"],
        "y": y,
        "p_stop": pool.p_stop,
        "p_final": p,
        "pred": pred,
        "recovered": (y == 1) & (pred == 1),
        "new_fp": (y == 0) & (pred == 1),
        "depth": run.depth,
        "hard_positive": strata["hard_positive"].to_numpy(dtype=bool)[pool.rows],
        "hard_near_boundary": strata["hard_near_boundary"].to_numpy(dtype=bool)[pool.rows],
        "flip_bin": strata["flip_bin"].to_numpy(dtype=object)[pool.rows],
        "severity": strata["severity_quintile"].to_numpy(dtype=int)[pool.rows],
        "stop_step": pool.stop_step,
    })


def summarize_arm(sub: pd.DataFrame, arm: str, baseline: str, l: int,
                  total_added: int | None = None, universe_n: int | None = None) -> dict:
    """单臂单预算的聚合指标（全部不含量级过小的人级信息）。"""
    y = sub["y"].to_numpy(int)
    rec = sub["recovered"].to_numpy(bool)
    fp = sub["new_fp"].to_numpy(bool)
    n = int(len(sub))
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    n_rec = int(rec.sum())
    n_fp = int(fp.sum())
    added = int(sub["depth"].sum()) if total_added is None else int(total_added)
    return {
        "baseline": baseline, "arm": arm, "L": int(l), "route": ARM_ROUTE.get(arm, ""),
        "info_scope": INFO_SCOPE,
        "pool_n": n, "pool_pos": pos, "pool_neg": neg,
        "recovered": n_rec, "new_fp": n_fp,
        "recovered_per_1000": 1000.0 * n_rec / n if n else np.nan,
        "new_fp_per_1000": 1000.0 * n_fp / n if n else np.nan,
        "net_per_1000": 1000.0 * (n_rec - n_fp) / n if n else np.nan,
        "recovery_rate_of_pool_pos": n_rec / pos if pos else np.nan,
        "added_items_total": added,
        "added_items_mean": added / n if n else np.nan,
        "added_items_per_1000": 1000.0 * added / n if n else np.nan,
        "items_per_recovered": V.safe_ratio(added, n_rec),
        "zero_recovery": bool(n_rec == 0),
        "universe_n": (int(universe_n) if universe_n else np.nan),
        "recovered_per_1000_universe": (1000.0 * n_rec / universe_n
                                        if universe_n else np.nan),
        "new_fp_per_1000_universe": (1000.0 * n_fp / universe_n if universe_n else np.nan),
        "added_items_per_1000_universe": (1000.0 * added / universe_n if universe_n else np.nan),
    }


def recovery_by_group(sub: pd.DataFrame, arm: str, l: int, baseline: str = "") -> pd.DataFrame:
    """各亚组挽回人数（G0..G7 + hard_positive/hard_near_boundary 两个跨组层）。

    `positives` 列**必须保留**：`evaluate.py` v1.1（r-seq C3c）要求门槛判定基于阳性数，
    缺列会被静默降级成"记录数门槛"，把小样本亚组当成可靠比较对象。
    """
    rows = []
    y = sub["y"].to_numpy(int)
    rec = sub["recovered"].to_numpy(bool)
    fp = sub["new_fp"].to_numpy(bool)
    groups = sub["group"].to_numpy(object)
    hp = sub["hard_positive"].to_numpy(bool)
    hnb = sub["hard_near_boundary"].to_numpy(bool)
    strata_def = [
        ("group", groups),
        ("hard_positive", np.where(hp, "hard_positive", "not_hard_positive").astype(object)),
        ("hard_near_boundary",
         np.where(hnb, "hard_near_boundary", "not_near_boundary").astype(object)),
    ]
    for dim, key in strata_def:
        for g in pd.unique(key):
            m = key == g
            N = int(m.sum())
            ny = int(y[m].sum())
            n_rec = int(rec[m].sum())
            n_fp = int(fp[m].sum())
            lo, hi = V.wilson_ci(n_rec, ny)
            rows.append({
                "baseline": baseline,
                "arm": arm, "L": int(l), "stratum_dim": dim, "stratum": str(g),
                # 亚组骨架（OUTPUT_CONVENTIONS §3）：group / N / positives / recall 必须齐
                "group": str(g), "N": N, "positives": ny,
                "recovered": n_rec, "new_fp": n_fp,
                "recall": V.safe_ratio(n_rec, ny),          # 复核后该亚组阳性被找回的比例
                "fnr": (1.0 - V.safe_ratio(n_rec, ny)) if ny else np.nan,
                "n_fn": ny - n_rec,
                "recovery_rate": V.safe_ratio(n_rec, ny),
                "share_of_recovered": V.safe_ratio(n_rec, int(rec.sum())),
                "recall_ci_low": lo, "recall_ci_high": hi,
                # evaluate.py v1.1.1（r-seq C9d）：裸 gate 已删除，门槛分召回/记录两口径
                "gate_recall": V.n_gate(ny),
                "gate_records": V.n_gate(N),
                "tests_reliable": bool(ny >= C.MIN_N_INFER),
                "info_scope": INFO_SCOPE,
            })
    return pd.DataFrame(rows)


# ==========================================================================
# 出表自检（OUTPUT_CONVENTIONS §4，原样照抄 + 允许扩展）
# ==========================================================================
def check_table(df: pd.DataFrame, kind: str, path: str) -> None:
    """kind: 'metric' | 'subgroup' | 'paired' | 'workpoint'"""
    need = {"metric": ["info_scope", "recall"],
            "subgroup": ["group", "N", "positives", "recall"],
            "paired": ["point", "lo", "hi", "p_value_recommended", "info_scope"],
            "workpoint": ["threshold_from_calib", "degenerate", "info_scope"]}[kind]
    miss = [c for c in need if c not in df.columns]
    assert not miss, f"{path}: 缺列 {miss}"
    assert "p_two_sided" not in df.columns, f"{path}: 用了已删除的 p_two_sided"
    assert not ({"record_id", "pattern_hash"} & set(df.columns)), f"{path}: 含逐人字段"
    if "gate" in df.columns:
        raise AssertionError(f"{path}: 不要用裸 gate，请改 gate_recall / gate_records")
    if "info_scope" in df.columns and (df["info_scope"] == "full90").any():
        raise AssertionError(f"{path}: full90 行必须单独出表")
    V.require_scope_column(df)
    print(f"[ok] {path}: {len(df)} 行")


# ==========================================================================
# 聚类 bootstrap 与阈值敏感性（评价层补充；CI 一律按 pattern_hash 聚类）
# ==========================================================================
def cluster_boot_rate_diff(
    clusters, a: np.ndarray, b: np.ndarray, *, reps: int = C.BOOTSTRAP_REPS,
    seed: int = C.BOOTSTRAP_SEED, alpha: float = C.ALPHA,
) -> dict:
    """两个布尔指标（如"被挽回"/"新增误报"）之差的聚类 bootstrap。

    返回每 1000 人的差值（a−b）点估计与百分位 CI；重抽样单位是 `pattern_hash`。
    其中 `p_boot_descriptive` 只是"重抽样分布跨零比例×2"，**不是检验 p 值**；
    配对检验请用 McNemar（`evaluate.mcnemar_exact`），见主表的 `p_value_recommended`。
    """
    from exp01.stats import cluster_bootstrap_indices

    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    c = np.asarray(clusters, dtype=object).ravel()
    if a.size != b.size:
        raise ValueError("a/b 长度不一致")
    if c.size != a.size:
        raise ValueError(f"clusters 长度 {c.size} != y/pred 长度 {a.size}（严禁错位传参）")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("a/b 含 NaN——零事件不要用 NaN 强行参与配对差，请用布尔数组")
    d = a - b
    point = 1000.0 * float(d.mean()) if d.size else float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for idx in cluster_bootstrap_indices(c, rng, reps):
        if idx.size == 0:
            continue
        vals.append(1000.0 * float(d[idx].mean()))
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if vals.size < 20:
        return {"diff_per_1000": point, "lo": np.nan, "hi": np.nan, "n_boot": int(vals.size),
                "n_clusters": int(pd.unique(c).size)}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min(float((vals <= 0).mean()), float((vals >= 0).mean()))
    return {
        "diff_per_1000": point, "lo": float(lo), "hi": float(hi),
        "p_boot_descriptive": float(min(1.0, p)), "n_boot": int(vals.size),
        "n_clusters": int(pd.unique(c).size),
    }


def cluster_boot_rate(
    clusters, a: np.ndarray, *, reps: int = C.BOOTSTRAP_REPS,
    seed: int = C.BOOTSTRAP_SEED, alpha: float = C.ALPHA,
) -> dict:
    """单个布尔指标的每 1000 人比例的聚类 bootstrap CI。"""
    from exp01.stats import cluster_bootstrap_indices

    a = np.asarray(a, dtype=float).ravel()
    c = np.asarray(clusters, dtype=object).ravel()
    if c.size != a.size:
        raise ValueError(f"clusters 长度 {c.size} != 指标长度 {a.size}")
    point = 1000.0 * float(a.mean()) if a.size else float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for idx in cluster_bootstrap_indices(c, rng, reps):
        if idx.size == 0:
            continue
        vals.append(1000.0 * float(a[idx].mean()))
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if vals.size < 20:
        return {"per_1000": point, "lo": np.nan, "hi": np.nan, "n_boot": int(vals.size)}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"per_1000": point, "lo": float(lo), "hi": float(hi), "n_boot": int(vals.size),
            "n_clusters": int(pd.unique(c).size)}


def threshold_sweep(sub: pd.DataFrame, taus) -> pd.DataFrame:
    """在**同一批最终概率**上扫判定阈值：固定阈值的敏感性（关键对照 #2）。

    `sub` 必须含 p_final / y / depth 列；对每个 tau 重算挽回与新增误报。
    注意：这是**同一批数据上**的换阈值，只用于判断结论方向是否依赖阈值，
    不得当作"在 calib 上选定工作点"的可部署结果。
    """
    y = sub["y"].to_numpy(int)
    p = sub["p_final"].to_numpy(float)
    pos = y == 1
    neg = y == 0
    n = len(sub)
    rows = []
    for tau in taus:
        pred = p >= float(tau)
        rec = int((pred & pos).sum())
        fp = int((pred & neg).sum())
        rows.append({
            "tau": float(tau), "pool_n": int(n), "pool_pos": int(pos.sum()),
            "recovered": rec, "new_fp": fp,
            "recovered_per_1000": 1000.0 * rec / n,
            "new_fp_per_1000": 1000.0 * fp / n,
            "recovery_rate_of_pool_pos": rec / int(pos.sum()) if pos.any() else np.nan,
            "info_scope": INFO_SCOPE,
        })
    return pd.DataFrame(rows)
