"""EXP-02D/E 用：解析式探针、目标函数与**有限视野规划**选题策略。

为什么要有这个模块
------------------
`probe.MaskedProbe.predict_after()` 每题要重跑 5 次 `predict_obs`（一次一种作答），
而 `predict_obs` 本身是 540 维稀疏 one-hot 的线性 logit。于是：

    logit(x_j = v) = logit_now − W[j, 0] + W[j, v+1]

其中 `W = coef.reshape(90, 6)`，列 0 = 未答、列 1..5 = 已答 0..4（与
`probe.encode_obs` 的编码严格一致）。该恒等式对任意行成立，所以多步规划的嵌套期望
可以解析地算出来，不必反复前向。**这不是近似**：`run_01_d_e_selftest.py` 对
`predict_obs` / `predict_after` 逐位对拍（残差只来自 `encode_obs` 的 float32 稀疏矩阵，
概率量级 ≤3e-6）。

条件作答分布（与官方 `answer_weights` 同口径）
-------------------------------------------
`weights()` 是 `probe.MaskedProbe.answer_weights()` 的批量推广：

    P(x_j = v | 已答) ≈ 归一化的、按 **该候选自身** 与已答项 MI 最高的 top-k 个
    已答项的两两条件分布平均        （与 `answer_weights` 逐位一致，见自检 S3）

差别只有一处：`weights()` 支持**分支状态**（多步规划里"假设已答"的题），
做法是把分支题按其 MI 秩**并入** top-k 集合（取秩最小的 k 个），这对并集是精确的。
为了速度，`top_answered()` 把"已答集合内部的 top-k"每步只算一次，各分支复用。

目标函数（**选题目标 = 终端分类器的期望损失**）
--------------------------------------------
`value(p, p_hard)` 越小越好，三种口径：

- `cost`     : λ_FN·p·1{p<τ} + λ_FP·(1−p)·1{p≥τ}   ← 与终端阈值 τ、漏报/误报成本一致
- `gain`     : min(p, 1−p)                          ← 规范 2.5 的"单步分类收益"（同 probe.gain）
- `hardrisk` : λ_FN·p·1{p<τ}·(1+γ·p_hard) + λ_FP·(1−p)·1{p≥τ}
                                                   ← 困难阳性加权漏报代价（p_hard 为辅助探针）

三种口径共用**同一个**终端分类器（主探针 + 同一个 τ）；只有"选哪一题"的目标不同。

规划策略
--------
    V_h(state) = min_j  E_{x_j}[ V_{h−1}(state ∪ {j = x_j}) ],   V_0 = value(p(state))

- h=1 → 单步（`one_step_gain` / `one_step_cost` / `one_step_hardrisk`）
- h=2 → 两步视野；h=3 → 三步视野（逐层重条件化，无冻结近似）

**候选池与 fanout（规范 2.10 要求报告池大小/筛选依据/影响）**

| 层 | 候选集 | 说明 |
|---|---|---|
| level-1 | 与已答集合 MI 之和最高的 `pool` 题 | 与 `probe.candidate_pool` 同口径；`pool=None` → 全部未答 |
| level-1 展开 | 值最小的 `beam` 个 | Beam Search |
| level-2/3 | 上一层**按值排序后**的前 `branch_cand` 个 | 复用同一 MI 池，但深层按值重排；否则池越大、深层有效覆盖越低，候选池效应会与实现细节混为一谈 |
| level-2 展开 | 值最小的 `inner_beam` 个 | 只在 h=3 用到 |

每步 fanout 与耗时写进 `last_stats`，实验脚本汇总成 `d_candidate_pool_effect.csv`。

隐私与泄漏
----------
策略只读 `observe(state)` 的 4 个字段（scores/answered/n_asked/order）。本模块没有任何
接口接受真实答卷、标签、总分或分层列；`run_trace` 只在回放结束后用 `post_hoc` 取标签。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config as C
from .policies import Policy
from .probe import N_CODES, encode_z, mask_rows

PAD = -1                     # 候选池无效位
BIG_RANK = 10 ** 6


# ==========================================================================
# 解析式探针
# ==========================================================================
class AnalyticProbe:
    """把一个已拟合的稀疏 one-hot 逻辑回归摊平成 (90, 6)，做精确解析前向与后缀概率。"""

    def __init__(self, model, tables=None, name: str = "main"):
        W = np.asarray(model.coef_, dtype=float)
        if W.ndim != 2 or W.shape[1] != C.N_ITEMS * N_CODES:
            raise ValueError(f"coef 形状 {W.shape} 与 (1,{C.N_ITEMS * N_CODES}) 不符")
        self.W = W[0].reshape(C.N_ITEMS, N_CODES).copy()
        self.b = float(np.asarray(model.intercept_).ravel()[0])
        self.tables = tables
        self.name = name
        self._rank_tbl = None
        self._mi = None
        if tables is not None:
            self._mi = np.asarray(tables.mi, dtype=float)
            # _rank_tbl[j, i] = i 在"与 j 的 MI 降序"里的名次
            order = np.argsort(-self._mi, axis=1, kind="stable")
            tbl = np.empty_like(order)
            rows = np.arange(C.N_ITEMS)[:, None]
            tbl[rows, order] = np.arange(C.N_ITEMS)[None, :]
            self._rank_tbl = tbl

    # --- 前向 -----------------------------------------------------------
    @staticmethod
    def codes(obs: dict[str, np.ndarray]) -> np.ndarray:
        """(n,90) int：未答=0，已答 0..4 → 1..5（与 probe.encode_obs 严格一致）。"""
        answered = np.asarray(obs["answered"], dtype=bool)
        scores = np.asarray(obs["scores"], dtype=float)
        return np.where(answered, np.nan_to_num(scores, nan=0.0) + 1.0, 0.0).astype(np.int64)

    def logit(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        codes = self.codes(obs)
        return self.b + self.W[np.arange(C.N_ITEMS)[None, :], codes].sum(axis=1)

    @staticmethod
    def p_from_logit(logit) -> np.ndarray:
        z = np.asarray(logit, dtype=float)
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def p(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.p_from_logit(self.logit(obs))

    def logit_after(self, logit, items, values) -> np.ndarray:
        """(n,m,v) 或对单一 (items, values) 的逐行解析 logit。"""
        items = np.asarray(items, dtype=np.int64)
        values = np.asarray(values, dtype=np.int64)
        idx = items - 1
        if items.ndim == 1:
            return np.asarray(logit, dtype=float) - self.W[idx, 0] + self.W[idx, values + 1]
        if values.ndim == 2:                                # (n,m) 同一取值
            values = values[:, :, None]
        base = np.asarray(logit, dtype=float)[:, None, None]
        return base - self.W[idx, 0][:, :, None] + self.W[idx, 1:][:, :, None] * 0 + \
            np.take_along_axis(self.W[idx, 1:], np.broadcast_to(values, (idx.shape[0], idx.shape[1], 1)), axis=2)

    def p_given(self, logit, items) -> np.ndarray:
        """(n,m,5)：在 logit 对应状态上追加问 items（1-based，(n,m) 或 (m,)）并答 0..4 后的概率。"""
        items = np.asarray(items, dtype=np.int64)
        if items.ndim == 1:
            items = np.broadcast_to(items[None, :], (np.asarray(logit).size, items.size)).copy()
        idx = items - 1
        base = np.asarray(logit, dtype=float)[:, None, None]
        return self.p_from_logit(base - self.W[idx, 0][:, :, None] + self.W[idx, 1:])

    # --- 候选池（MI 之和，与 probe.candidate_pool 同口径） ---------------
    def _mi_sum(self, obs, extras: Sequence[tuple] = ()) -> np.ndarray:
        answered = np.asarray(obs["answered"], dtype=bool)
        score = (self._mi @ answered.astype(float).T).T.copy()          # (n,90)
        for extra in extras:
            item = np.asarray(extra[0], dtype=np.int64) - 1
            score += self._mi[:, item].T
        return score

    def _branch_mask(self, obs, extras) -> np.ndarray:
        answered = np.asarray(obs["answered"], dtype=bool)
        mask = answered.copy()
        n = mask.shape[0]
        for extra in extras:
            item = np.asarray(extra[0], dtype=np.int64) - 1
            mask[np.arange(n), item] = True
        return mask

    def screen(self, obs, extras: Sequence[tuple] = (), pool: int | None = 25) -> np.ndarray:
        """(n,m) 候选池（1-based，MI 之和降序），不足 pool 的位置填 -1。"""
        score = self._mi_sum(obs, extras)
        mask = self._branch_mask(obs, extras)
        score = np.where(mask, -np.inf, score)
        m = C.N_ITEMS if pool is None else int(min(max(int(pool), 1), C.N_ITEMS))
        order = np.argsort(-score, axis=1, kind="stable")[:, :m]
        cand = (order + 1).astype(np.int64)
        valid = np.take_along_axis(~mask, order, axis=1)
        cand[~valid] = PAD
        return cand

    # --- 条件作答分布 ---------------------------------------------------
    def top_answered(self, obs, cand: np.ndarray, top_k: int = 3):
        """已答集合内部、对每个候选 MI 最高的前 top_k 项（每步算一次，各分支复用）。

        返回 (items (n,m,k) 0-based，vals (n,m,k)，valid (n,m,k))。
        """
        if self._rank_tbl is None:
            raise RuntimeError("AnalyticProbe 没有 AssociationTables，无法估计作答分布")
        answered = np.asarray(obs["answered"], dtype=bool)
        scores_int = np.nan_to_num(np.asarray(obs["scores"], dtype=float), nan=0.0).astype(np.int64)
        cand = np.asarray(cand, dtype=np.int64)
        n, m = cand.shape
        k = int(min(top_k, C.N_ITEMS))
        items = np.full((n, m, k), -1, dtype=np.int64)
        vals = np.zeros((n, m, k), dtype=np.int64)
        valid = np.zeros((n, m, k), dtype=bool)
        for c in range(m):
            j = cand[:, c]
            row_rank = self._rank_tbl[np.clip(j - 1, 0, C.N_ITEMS - 1)]      # (n,90)
            cost = np.where(answered, row_rank, BIG_RANK)
            idx = np.argpartition(cost, k - 1, axis=1)[:, :k]
            v = np.take_along_axis(answered, idx, axis=1)
            items[:, c, :] = idx
            vals[:, c, :] = np.take_along_axis(scores_int, idx, axis=1)
            valid[:, c, :] = v & (j[:, None] >= 1)
        return items, vals, valid

    def weights(
        self,
        obs,
        cand: np.ndarray,
        extras: Sequence[tuple] = (),
        top_k: int = 3,
        pre=None,
    ) -> np.ndarray:
        """(n,m,5)：P(x_cand = 0..4 | 已答 ∪ extras)。

        extras: [(item (n,), value (n,))]；分支题按其 MI 秩并入 top-k 集合（并集精确）。
        """
        cand = np.asarray(cand, dtype=np.int64)
        n, m = cand.shape
        items, vals, valid = self.top_answered(obs, cand, top_k) if pre is None else pre
        k = items.shape[2]
        for extra in extras:
            e0 = np.asarray(extra[0], dtype=np.int64) - 1
            ev = np.asarray(extra[1], dtype=np.int64)
            safe = np.clip(cand - 1, 0, C.N_ITEMS - 1)
            e_rank = self._rank_tbl[safe, e0[:, None]]                     # (n,m)
            cur_rank = self._rank_tbl[safe[:, :, None], items]             # (n,m,k)
            allrank = np.concatenate([cur_rank, e_rank[:, :, None]], axis=2)
            keep = np.argsort(allrank, axis=2, kind="stable")[:, :, :k]
            items = np.take_along_axis(
                np.concatenate([items, np.broadcast_to(e0[:, None, None], (n, m, 1))], axis=2), keep, 2)
            vals = np.take_along_axis(
                np.concatenate([vals, np.broadcast_to(ev[:, None, None], (n, m, 1))], axis=2), keep, 2)
            valid = np.take_along_axis(
                np.concatenate([valid, np.ones((n, m, 1), dtype=bool)], axis=2), keep, 2)
        safe = np.clip(cand - 1, 0, C.N_ITEMS - 1)
        cond = self.tables.cond[safe[:, :, None], items, vals]             # (n,m,k,5)
        denom = np.maximum(valid.sum(axis=2)[:, :, None], 1)
        w = (cond * valid[:, :, :, None]).sum(axis=2) / denom
        empty = valid.sum(axis=2) == 0
        if empty.any():
            w[empty] = self.tables.marginal[safe[empty]]
        w = np.clip(w, 1e-9, None)
        w /= w.sum(axis=-1, keepdims=True)
        w[cand < 1] = 1.0 / C.N_VALUES
        return w

    # --- 单步贪心（与 probe.greedy_choice 对拍用） ----------------------
    def greedy_choice_gain(self, obs, pool: int | None = 25) -> np.ndarray:
        logit = self.logit(obs)
        cand = self.screen(obs, (), pool)
        w = self.weights(obs, cand)
        p_after = self.p_given(logit, cand)
        val = (w * np.minimum(p_after, 1.0 - p_after)).sum(axis=-1)
        val = np.where(cand >= 1, val, np.inf)
        pick = cand[np.arange(cand.shape[0]), np.argmin(val, axis=1)]
        bad = pick < 1
        if bad.any():
            answered = np.asarray(obs["answered"], dtype=bool)
            for i in np.where(bad)[0]:
                rem = np.where(~answered[i])[0]
                if rem.size == 0:
                    raise RuntimeError("已答满 90 题，无题可问")
                pick[i] = int(rem[0]) + 1
        return pick


def fit_aux_probe(
    ds,
    ids,
    target: np.ndarray,
    *,
    seed: int = C.SPLIT_SEED,
    C_reg: float = 0.5,
    n_draws: int = 2,
    mask_levels=None,
):
    """用**训练行**拟合一个辅助探针（目标可为 `hard_positive` 等派生标签）。

    口径：辅助监督来自冻结分组派生的 `hard_positive`，不是逐题语义、也不是完整答卷
    聚合量。按规范 2.4 属"训练时用规则组别作辅助监督"，报告里必须单独标注。
    """
    from scipy import sparse

    ids = np.asarray(ids, dtype=np.int64)
    if not bool(np.all(np.asarray(ds.split)[ids] == "train")):
        raise PermissionError("辅助探针只能用训练集拟合（规范 2.6）")
    X = np.asarray(ds.X[ids], dtype=float)
    y = np.asarray(target, dtype=int).ravel()
    if y.size != ids.size or np.unique(y).size < 2:
        raise ValueError("辅助探针目标必须与训练行等长且两类都有")
    rng = np.random.default_rng(seed)
    blocks, tg = [], []
    for _ in range(n_draws):
        blocks.append(encode_z(mask_rows(X, rng) if mask_levels is None
                               else mask_rows(X, rng, mask_levels)))
        tg.append(y)
    Xf = sparse.vstack(blocks, format="csr")
    clf = LogisticRegression(C=C_reg, max_iter=2000, solver="lbfgs", random_state=seed)
    clf.fit(Xf, np.concatenate(tg))
    return clf


# ==========================================================================
# 目标函数
# ==========================================================================
def value_decision(p, lam_fn: float, lam_fp: float, p_hard=None, gamma: float = 0.0):
    """**与阈值无关**的贝叶斯期望代价（越小越好）：min(λ_FN·p, λ_FP·(1−p))。

    为什么不用"固定阈值 τ 的期望损失"：那是
        λ_FN·p·1{p<τ} + λ_FP·(1−p)·1{p≥τ}，
    在 p<τ 一侧恒等于 λ_FN·p（随 p 单调降），于是"最优选题"退化成"把 p 推向 0"，
    并且各臂的 p 尺度不同会让同一 τ 变得不可比（一轮实测：各臂在 calib 上取到的
    spec≥0.90 阈值从 0.165 跨到 0.938）。改用决策代价 g(p)=min(λ_FN·p, λ_FP·(1−p))
    后：隐式判定点 p*=λ_FP/(λ_FN+λ_FP)=1/6 对 λ=5:1，目标不含任何臂特定阈值，
    λ_FN=λ_FP=1 时正好退化为 min(p,1−p)（即规范 2.5 的"单步分类收益"）。

    gamma>0 时对困难阳性（p_hard 高）加权漏报，仍然不含阈值。
    """
    p = np.asarray(p, dtype=float)
    fn = lam_fn * p
    if p_hard is not None and gamma:
        fn = fn * (1.0 + gamma * np.asarray(p_hard, dtype=float))
    return np.minimum(fn, lam_fp * (1.0 - p))


def value_risk(p):
    """min(p, 1−p)：规范 2.5 的"单步分类收益"口径（最小化它 = 最大化收益）。"""
    p = np.asarray(p, dtype=float)
    return np.minimum(p, 1.0 - p)


def _objective_value(objective, p, *, tau, lam_fn, lam_fp, p_hard, gamma):
    """`tau` 只保留在签名里以兼容旧调用；三个目标都**与阈值无关**（见 value_decision）。"""
    if objective == "gain":                                  # λ_FN=λ_FP=1 的特例
        return value_risk(p)
    if objective == "cost":
        return value_decision(p, lam_fn, lam_fp)
    if objective == "hardrisk":
        if p_hard is None:
            raise ValueError("hardrisk 目标需要辅助探针 p_hard")
        return value_decision(p, lam_fn, lam_fp, p_hard=p_hard, gamma=gamma)
    raise ValueError(f"unknown objective: {objective}")


# ==========================================================================
# 规划策略
# ==========================================================================
@dataclass
class PlanPolicy(Policy):
    """有限视野规划选题（horizon=1 即单步）。字段含义见模块文档。"""

    name: str = "plan"
    horizon: int = 1
    objective: str = "cost"
    ap: AnalyticProbe | None = None
    ap_hard: AnalyticProbe | None = None
    tau: float = 0.5
    lam_fn: float = 5.0
    lam_fp: float = 1.0
    gamma: float = 2.0
    pool: int = 25
    beam: int = 6
    branch_cand: int = 6
    inner_beam: int = 2
    kind: str = "dynamic"
    route: str = "pure_data"
    last_stats: dict = field(default_factory=dict)

    # --- 内部工具 -------------------------------------------------------
    def _val(self, p, p_hard=None):
        return _objective_value(
            self.objective, p, tau=self.tau, lam_fn=self.lam_fn, lam_fp=self.lam_fp,
            p_hard=p_hard, gamma=self.gamma,
        )

    def _uses_hard(self) -> bool:
        return self.objective == "hardrisk" and self.ap_hard is not None

    def _slice_pre(self, pre, b: int):
        return tuple(x[:, :b] for x in pre)

    @staticmethod
    def _reorder_pre(pre, order: np.ndarray):
        """把 top_answered 的三张表按列重排（与候选重排保持对齐）。"""
        return tuple(np.take_along_axis(x, order[:, :, None], axis=1) for x in pre)

    @staticmethod
    def _reorder_values(x: np.ndarray, order: np.ndarray) -> np.ndarray:
        return np.take_along_axis(x, order[:, :, None], axis=1)

    @staticmethod
    def _exclude(cand, val, exclude_items):
        """把已在本分支答过的题从候选里剔除（值置 +inf）。"""
        out = np.asarray(val, dtype=float).copy()
        for it in exclude_items:
            out = np.where(np.asarray(cand) == np.asarray(it)[:, None], np.inf, out)
        return np.where(np.asarray(cand) >= 1, out, np.inf)

    # --- 递归值函数 -----------------------------------------------------
    def _value_h(self, obs, sub, pre, logit, logit_h, hop: int, exclude=()) -> np.ndarray:
        """从当前状态起、自有 `hop` 步可看的最小期望损失 (n,)。

        `sub`: 本层候选题 (n,b)；`pre`: 该候选集对应的 top_answered；
        `exclude`: 本分支已答（或假设已答）的题，必须从候选中剔除。
        """
        ap = self.ap
        extras = tuple(exclude) if exclude else ()
        w = ap.weights(obs, sub, extras=extras, pre=pre)
        pa = ap.p_given(logit, sub)
        pha = self.ap_hard.p_given(logit_h, sub) if self._uses_hard() else None
        val = (w * self._val(pa, pha)).sum(axis=-1)                        # (n,b) E_v[V_{hop-1}]
        val = self._exclude(sub, val, [e[0] for e in extras])
        if hop == 1:
            return np.min(val, axis=1)

        n, b = sub.shape
        # 深层候选 = 按**本层值**排序后的前 branch_cand 个（不是按 MI 序切片，
        # 否则池越大、深层候选的有效覆盖率越低，会把候选池效应和实现细节混在一起）
        order_all = np.argsort(val, axis=1, kind="stable")
        sub_ord = np.take_along_axis(sub, order_all, axis=1)
        w_ord = np.take_along_axis(w, order_all[:, :, None], axis=1)
        pre_ord = self._reorder_pre(pre, order_all)
        nb = int(min(self.inner_beam, b))
        item = sub_ord[:, :nb]
        wb = w_ord[:, :nb]
        sub_next = sub_ord[:, : int(min(self.branch_cand, b))]
        pre_next = self._slice_pre(pre_ord, sub_next.shape[1])
        total = np.zeros((n, nb), dtype=float)
        for bi in range(nb):
            j = item[:, bi]
            acc = np.zeros(n, dtype=float)
            for v in range(C.N_VALUES):
                vv = np.full(n, v, dtype=np.int64)
                logit2 = logit - ap.W[j - 1, 0] + ap.W[j - 1, v + 1]
                logit_h2 = None
                if self._uses_hard():
                    logit_h2 = logit_h - self.ap_hard.W[j - 1, 0] + self.ap_hard.W[j - 1, v + 1]
                acc += wb[:, bi, v] * self._value_h(
                    obs, sub_next, pre_next, logit2, logit_h2, hop - 1, exclude + ((j, vv),)
                )
            total[:, bi] = acc
        total = np.where(item >= 1, total, np.inf)
        return np.min(total, axis=1)

    # --- 主入口 ---------------------------------------------------------
    def next_item(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        ap = self.ap
        n = int(obs["n_asked"].shape[0])
        logit = ap.logit(obs)
        logit_h = self.ap_hard.logit(obs) if self._uses_hard() else None

        cand = ap.screen(obs, (), self.pool)
        pre = ap.top_answered(obs, cand)
        w = ap.weights(obs, cand, pre=pre)
        pa = ap.p_given(logit, cand)
        pha = self.ap_hard.p_given(logit_h, cand) if self._uses_hard() else None
        v1 = (w * self._val(pa, pha)).sum(axis=-1)                         # (n,m1)
        v1 = self._exclude(cand, v1, [])

        if self.horizon <= 1:
            pick = cand[np.arange(n), np.argmin(v1, axis=1)]
            n_expand = 1
        else:
            order_all = np.argsort(v1, axis=1, kind="stable")
            cand_ord = np.take_along_axis(cand, order_all, axis=1)
            w_ord = np.take_along_axis(w, order_all[:, :, None], axis=1)
            pre_ord = self._reorder_pre(pre, order_all)
            b = int(min(self.beam, cand.shape[1]))
            item = cand_ord[:, :b]
            wb = w_ord[:, :b]
            sub_next = cand_ord[:, : int(min(self.branch_cand, cand.shape[1]))]
            pre_next = self._slice_pre(pre_ord, sub_next.shape[1])
            total = np.zeros((n, b), dtype=float)
            for bi in range(b):
                j = item[:, bi]
                acc = np.zeros(n, dtype=float)
                for v in range(C.N_VALUES):
                    vv = np.full(n, v, dtype=np.int64)
                    logit2 = logit - ap.W[j - 1, 0] + ap.W[j - 1, v + 1]
                    logit_h2 = None
                    if self._uses_hard():
                        logit_h2 = logit_h - self.ap_hard.W[j - 1, 0] + self.ap_hard.W[j - 1, v + 1]
                    acc += wb[:, bi, v] * self._value_h(
                        obs, sub_next, pre_next, logit2, logit_h2, self.horizon - 1,
                        exclude=((j, vv),),
                    )
                total[:, bi] = acc
            total = np.where(item >= 1, total, np.inf)
            pick = item[np.arange(n), np.argmin(total, axis=1)]
            n_expand = int(b * C.N_VALUES)

        bad = pick < 1
        if bad.any():
            answered = np.asarray(obs["answered"], dtype=bool)
            for i in np.where(bad)[0]:
                rem = np.where(~answered[i])[0]
                if rem.size == 0:
                    raise RuntimeError("已答满 90 题，无题可问")
                pick[i] = int(rem[0]) + 1
        self.last_stats = {
            "horizon": int(self.horizon),
            "objective": self.objective,
            "pool": int(self.pool),
            "beam": int(self.beam),
            "branch_cand": int(self.branch_cand),
            "inner_beam": int(self.inner_beam),
            "n_expand": int(n_expand),
            "p_now_mean": float(np.mean(ap.p_from_logit(logit))),
        }
        return pick.astype(np.int64)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "route": self.route,
            "algo": "beam-value-ranked-v3",
            "label_zh": f"有限视野规划 h={self.horizon}（目标 {self.objective}）",
            "horizon": int(self.horizon),
            "objective": self.objective,
            "tau": float(self.tau),
            "lam_fn": float(self.lam_fn),
            "lam_fp": float(self.lam_fp),
            "gamma": float(self.gamma),
            "pool": int(self.pool),
            "beam": int(self.beam),
            "branch_cand": int(self.branch_cand),
            "inner_beam": int(self.inner_beam),
        }


def make_plan_policy(
    name: str,
    ap: AnalyticProbe,
    *,
    horizon: int,
    objective: str = "cost",
    ap_hard: AnalyticProbe | None = None,
    tau: float = 0.5,
    lam_fn: float = 5.0,
    lam_fp: float = 1.0,
    gamma: float = 2.0,
    pool: int = 25,
    beam: int = 6,
    branch_cand: int = 6,
    inner_beam: int = 2,
) -> PlanPolicy:
    return PlanPolicy(
        name=name, horizon=horizon, objective=objective, ap=ap, ap_hard=ap_hard,
        tau=tau, lam_fn=lam_fn, lam_fp=lam_fp, gamma=gamma, pool=pool, beam=beam,
        branch_cand=branch_cand, inner_beam=inner_beam,
    )


# ==========================================================================
# 批量回放（逐题记录概率轨迹，D/E 共用）
# ==========================================================================
def run_trace(
    env,
    ids,
    policy,
    k_max: int,
    *,
    ap: AnalyticProbe | None = None,
    ap_hard: AnalyticProbe | None = None,
    prefix_items: Iterable[int] = (),
) -> dict[str, np.ndarray]:
    """按策略回放 k_max 步，记录题号、作答、主/辅探针概率轨迹。**无早停**。

    `prefix_items` 先由环境统一提问（所有策略共享同一初始状态，用于"同起始状态"对照），
    之后策略接手；返回的 items/answers 只含策略接手的部分。
    """
    ids = np.asarray(ids, dtype=np.int64).ravel()
    n = ids.size
    state = env.reset(ids)
    prefix_items = [int(v) for v in prefix_items]
    for it in prefix_items:
        _, state = env.step(state, np.full(n, it, dtype=np.int64))
    if hasattr(policy, "reset"):
        policy.reset(n)

    items = np.full((n, k_max), PAD, dtype=np.int16)
    answers = np.full((n, k_max), -1, dtype=np.int8)
    p = np.full((n, k_max + 1), np.nan, dtype=float)
    p_hard = np.full((n, k_max + 1), np.nan, dtype=float) if ap_hard is not None else None
    if ap is not None:
        p[:, 0] = ap.p(env.observe(state))
    if ap_hard is not None:
        p_hard[:, 0] = ap_hard.p(env.observe(state))

    for k in range(k_max):
        obs = env.observe(state)
        nxt = np.asarray(policy.next_item(obs)).ravel().astype(np.int64)
        if nxt.size != n:
            raise ValueError(f"policy 返回 {nxt.size} 个题号，期望 {n}")
        scores, state = env.step(state, nxt)
        items[:, k] = nxt
        answers[:, k] = scores.astype(np.int8)
        if ap is not None:
            p[:, k + 1] = ap.p(env.observe(state))
        if ap_hard is not None:
            p_hard[:, k + 1] = ap_hard.p(env.observe(state))

    return {
        "ids": ids,
        "prefix_items": np.asarray(prefix_items, dtype=np.int16),
        "items": items,
        "answers": answers,
        "p": p,
        "p_hard": p_hard if p_hard is not None else np.zeros((0, 0)),
        "n_asked_total": np.full(n, len(prefix_items) + k_max, dtype=np.int16),
        "split": np.full(n, env.split, dtype=object),
    }
