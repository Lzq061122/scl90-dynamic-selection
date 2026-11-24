"""序贯测评环境：按受测者回放真实历史作答。

设计要点
--------
1. **环境是唯一允许接触完整答卷的地方**。`State` 里保存真实答卷（`_truth`，私有
   属性、`repr=False`），但对外只有三条通道：
   - `observe(state)` → 已答题号 / 分数 / 掩码（策略与分类器**唯一**合法输入）
   - `step(state, items)` → 环境返回真实作答（环境反馈）
   - `post_hoc(state)` → 真实标签 / 完整总分 / 模式哈希（**只允许事后评价**）
2. **未答 NaN ≠ 已答 0 分**：`scores` 里未答恒为 `np.nan`，已答 0 分是 `0.0`。
   所有编码都必须先看 `answered`，不得用 `np.nan_to_num` 把未答变成 0。
3. **批量锁步**：`run_batch` 一次推进整批受测者；停止的受测者在后台继续被提问
   （回放无成本），但只有 `[:stop_step]` 进入记录与指标。这样策略选择仍是逐人的。
4. **轨迹落盘必须过隐私闸**：`write_traces` 只接受 `outputs/_traces/` 或 `private/`。

最小用法
--------
>>> from exp02 import data, env, policies
>>> ds = data.get_dataset()
>>> e = env.SequentialEnv(ds, "val")
>>> st = e.reset(e.sample_ids(50, seed=0))
>>> pol = policies.OriginalOrderPolicy()
>>> pol.reset(50)
>>> obs = e.observe(st)
>>> scores, st = e.step(st, pol.next_item(obs))
>>> assert np.all(scores == ds.X[st.idx, pol.order()[0] - 1])
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config as C
from . import data as D

OBS_KEYS = ("scores", "answered", "n_asked", "order", "Z")


# ==========================================================================
# State
# ==========================================================================
@dataclass
class State:
    """一批受测者的当前作答状态。

    字段
    ----
    idx      (n,) 数据集行号（**不是** record_id；行号不含标签语义）
    scores   (n,90) float，已答=0..4，未答=NaN
    answered (n,90) bool
    order    (n,90) int16，1-based 题号，按提问先后填写，未问=-1
    n_asked  (n,) int16，已答题数
    _truth   (n,90) int8，真实答卷。私有：只有环境自己可以读。
    """

    idx: np.ndarray
    scores: np.ndarray
    answered: np.ndarray
    order: np.ndarray
    n_asked: np.ndarray
    _truth: np.ndarray = field(repr=False, default=None)

    def __len__(self) -> int:
        return int(self.idx.size)

    @property
    def n(self) -> int:
        return int(self.idx.size)

    def copy(self) -> "State":
        return State(
            idx=self.idx.copy(),
            scores=self.scores.copy(),
            answered=self.answered.copy(),
            order=self.order.copy(),
            n_asked=self.n_asked.copy(),
            _truth=None if self._truth is None else self._truth.copy(),
        )


# ==========================================================================
# SequentialEnv
# ==========================================================================
class SequentialEnv:
    """按受测者回放历史真实作答的环境。

    Parameters
    ----------
    ds : exp01.data.Dataset
    split : 'train' | 'val' | 'test'
        `val` 是唯一允许正式报告的分区；`train` 用于开发/训练；
        `test` 只在 Lead 汇总时读一次（规范 2.6）。
    """

    def __init__(self, ds: D.Dataset, split: str = C.REPORT_SPLIT):
        if split not in C.SPLIT_NAMES:
            raise ValueError(f"unknown split: {split}")
        self.ds = ds
        self.split = split
        self._ids = {s: np.where(ds.split == s)[0] for s in C.SPLIT_NAMES}

    # --- 受测者选择 -----------------------------------------------------
    @property
    def ids(self) -> np.ndarray:
        return self._ids[self.split].copy()

    def sample_ids(
        self,
        n: int | None = None,
        seed: int = 0,
        groups=None,
        positive: bool | None = None,
        view: str | None = None,
    ) -> np.ndarray:
        """从当前 split 抽样。

        view 可用 'fit'/'calib'（train 内部子分区）——此时 split 必须是 train。
        """
        ids = self._ids[self.split]
        if view is not None:
            view_arr = D.calib_view(self.ds)
            ids = ids[view_arr[ids] == view]
        if groups is not None:
            groups = (groups,) if isinstance(groups, str) else tuple(groups)
            ids = ids[np.isin(self.ds.group_name[ids], groups)]
        if positive is not None:
            ids = ids[self.ds.y[ids] == (1 if positive else 0)]
        if n is not None and n < ids.size:
            rng = np.random.default_rng(seed)
            ids = np.sort(rng.choice(ids, size=n, replace=False))
        return ids

    # --- 环境协议 -------------------------------------------------------
    def reset(self, ids=None, n: int | None = None, seed: int = 0) -> State:
        """建立初始状态（一道题都没答）。"""
        if ids is None:
            ids = self.sample_ids(n, seed=seed)
        ids = np.asarray(ids, dtype=np.int64).ravel()
        if ids.size == 0:
            raise ValueError("empty batch")
        if ids.min() < 0 or ids.max() >= len(self.ds):
            raise IndexError("ids 越界")
        n = ids.size
        return State(
            idx=ids.copy(),
            scores=np.full((n, C.N_ITEMS), np.nan, dtype=float),
            answered=np.zeros((n, C.N_ITEMS), dtype=bool),
            order=np.full((n, C.N_ITEMS), -1, dtype=np.int16),
            n_asked=np.zeros(n, dtype=np.int16),
            _truth=self.ds.X[ids].astype(np.int8),
        )

    def step(self, state: State, items) -> tuple[np.ndarray, State]:
        """向每位受测者问一道题，返回真实作答并**就地**更新 state。

        items : (n,) int，1-based 题号（也接受标量 → 整批问同一题）
        返回 : (scores (n,) float, state)
        """
        n = state.n
        arr = np.asarray(items)
        if arr.ndim == 0:
            arr = np.full(n, int(arr), dtype=np.int64)
        arr = arr.ravel()
        if arr.shape[0] != n:
            raise ValueError(f"items 长度 {arr.shape[0]} != 批大小 {n}")
        if not np.issubdtype(arr.dtype, np.integer):
            if not np.all(np.equal(np.mod(arr, 1), 0)):
                raise TypeError("items 必须是整数题号")
        arr = arr.astype(np.int64)
        if arr.min() < 1 or arr.max() > C.N_ITEMS:
            raise IndexError(f"题号必须在 1..{C.N_ITEMS}，收到 [{arr.min()},{arr.max()}]")
        rows = np.arange(n)
        if state.answered[rows, arr - 1].any():
            bad = int(np.where(state.answered[rows, arr - 1])[0][0])
            raise RuntimeError(f"第 {bad} 行重复提问已答题（题号 {arr[bad]}）")
        if (state.n_asked >= C.N_ITEMS).any():
            raise RuntimeError("已答满 90 题，无法继续提问")

        scores = state._truth[rows, arr - 1].astype(float)
        state.scores[rows, arr - 1] = scores
        state.answered[rows, arr - 1] = True
        state.order[rows, state.n_asked] = arr.astype(np.int16)
        state.n_asked = (state.n_asked + 1).astype(np.int16)
        return scores, state

    def observe(self, state: State) -> dict[str, np.ndarray]:
        """**策略与分类器唯一合法信息通道**：已答题号 / 分数 / 掩码。"""
        return {
            "scores": state.scores.copy(),
            "answered": state.answered.copy(),
            "n_asked": state.n_asked.copy(),
            "order": state.order.copy(),
            "Z": state.scores.copy(),
        }

    def observe_row(self, state: State, i: int) -> dict[str, np.ndarray]:
        obs = self.observe(state)
        return {k: v[i : i + 1].copy() for k, v in obs.items()}

    def remaining(self, state: State) -> np.ndarray:
        """(n,90) bool：还没问过的题。"""
        return ~state.answered

    def candidates(self, state: State) -> list[np.ndarray]:
        """逐行的候选题号（1-based）列表，方便动态策略使用。"""
        return [np.where(~state.answered[i])[0] + 1 for i in range(state.n)]

    # --- 事后评价通道 ---------------------------------------------------
    def post_hoc(self, state: State) -> dict[str, np.ndarray]:
        """真实标签与完整答卷派生量。**只允许事后评价使用**，禁止进策略/特征。"""
        idx = state.idx
        return {
            "record_id": self.ds.record_id[idx],
            "pattern_hash": self.ds.pattern_hash[idx],
            "y": self.ds.y[idx].astype(np.int8),
            "group": self.ds.group_name[idx].astype(object),
            "total": self.ds.total[idx].astype(np.int64),
            "pst": self.ds.pst[idx].astype(np.int64),
            "max_factor_mean": self.ds.max_factor_mean[idx].astype(float),
            "margins": self.ds.margins[idx].astype(float),
            "split": np.full(idx.size, self.split, dtype=object),
        }

    def truth_matrix(self, state: State) -> np.ndarray:
        """完整答卷（(n,90) int8）。仅供**环境内部 / 事后评价**；不得传给策略。"""
        return state._truth.copy()


# ==========================================================================
# 批量回放
# ==========================================================================
@dataclass
class BatchResult:
    """一次批量回放的记录。`stop_step` 之后的内容无效，消费时必须按它切片。"""

    ids: np.ndarray                 # (n,) 数据集行号
    items: np.ndarray               # (n,k_max) int16，1-based，无效位 -1
    answers: np.ndarray             # (n,k_max) int8，无效位 -1
    p: np.ndarray | None            # (n,k_max+1) float，已答 k 题后的阳性概率
    n_asked: np.ndarray             # (n,) int16，停止时的已答题量
    stop_step: np.ndarray           # (n,) int16，= n_asked
    stop_reason: np.ndarray         # (n,) object：'budget' | 自定义停止原因
    pred: np.ndarray | None         # (n,) int8，在 stop_step 处的判定
    state: State
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.ids.size)

    def record(self, i: int) -> dict[str, Any]:
        """第 i 位受测者的**有效前缀**（按 stop_step 切）。"""
        k = int(self.stop_step[i])
        nasked = int(self.n_asked[i])
        out = {
            "row": int(self.ids[i]),
            "k_max": int(self.items.shape[1]),
            "n_asked": nasked,
            "stop_step": k,
            "stop_reason": str(self.stop_reason[i]),
            "items": [int(v) for v in self.items[i, :k]],
            "answers": [int(v) for v in self.answers[i, :k]],
        }
        if self.p is not None:
            out["p_trace"] = [float(v) for v in self.p[i, : k + 1]]
            out["p_final"] = float(self.p[i, k])
            out["risk_trace"] = [float(min(v, 1.0 - v)) for v in self.p[i, : k + 1]]
        if self.pred is not None:
            out["pred"] = int(self.pred[i])
        return out


def _predict(probe, calibration, obs) -> np.ndarray:
    p = np.asarray(probe.predict_obs(obs), dtype=float).ravel()
    if calibration is not None:
        p = np.asarray(calibration.transform(p), dtype=float).ravel()
    return p


def run_batch(
    env: SequentialEnv,
    ids,
    policy,
    k_max: int,
    *,
    probe=None,
    calibration=None,
    threshold: float | None = None,
    stop_fn: Callable[[dict, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    meta: dict | None = None,
) -> BatchResult:
    """按策略批量回放。

    参数
    ----
    ids      : 受测者行号
    policy   : 有 `reset(n)` 与 `next_item(obs) -> (n,) 1-based 题号`
    k_max    : 固定题量上限（EXP-02A 关闭早停就是不给 stop_fn）
    probe    : 有 `predict_obs(obs) -> (n,)`；给了才记录概率轨迹与判定
    threshold: 判定阈值（默认 0.5）；只在 stop_step 处取概率
    stop_fn  : (obs, p) -> (stop_mask bool, reason object)。返回 True 即停止；
               已停止的受测者不再改变记录（但仍在后台被提问，见模块文档）
    """
    ids = np.asarray(ids, dtype=np.int64).ravel()
    n = ids.size
    state = env.reset(ids)
    if hasattr(policy, "reset"):
        policy.reset(n)

    items = np.full((n, k_max), -1, dtype=np.int16)
    answers = np.full((n, k_max), -1, dtype=np.int8)
    p = np.full((n, k_max + 1), np.nan, dtype=float) if probe is not None else None
    stop_step = np.full(n, k_max, dtype=np.int16)
    stop_reason = np.array(["budget"] * n, dtype=object)
    stopped = np.zeros(n, dtype=bool)

    if probe is not None:
        p[:, 0] = _predict(probe, calibration, env.observe(state))

    for k in range(k_max):
        obs = env.observe(state)
        nxt = np.asarray(policy.next_item(obs)).ravel()
        if nxt.shape[0] != n:
            raise ValueError(f"policy 返回 {nxt.shape[0]} 个题号，期望 {n}")
        scores, state = env.step(state, nxt)
        items[:, k] = nxt.astype(np.int16)
        answers[:, k] = scores.astype(np.int8)
        if probe is not None:
            p[:, k + 1] = _predict(probe, calibration, env.observe(state))
        if stop_fn is not None:
            s, r = stop_fn(env.observe(state), None if p is None else p[:, k + 1])
            s = np.asarray(s, dtype=bool).ravel()
            if s.shape[0] != n:
                raise ValueError("stop_fn 返回的掩码长度不对")
            newly = s & (~stopped)
            if newly.any():
                r_arr = np.asarray(r, dtype=object).ravel()
                if r_arr.shape[0] == 1:
                    r_arr = np.full(n, r_arr[0], dtype=object)
                stop_step[newly] = k + 1
                stop_reason[newly] = r_arr[newly]
                stopped |= newly
        if stopped.all():
            break

    pred = None
    if probe is not None:
        thr = 0.5 if threshold is None else float(threshold)
        pred = (p[np.arange(n), stop_step] >= thr).astype(np.int8)

    return BatchResult(
        ids=ids,
        items=items,
        answers=answers,
        p=p,
        n_asked=state.n_asked.copy(),
        stop_step=stop_step,
        stop_reason=stop_reason,
        pred=pred,
        state=state,
        meta=dict(meta or {}),
    )


def run_fixed(
    env: SequentialEnv,
    ids,
    order,
    k_max: int,
    **kwargs,
) -> BatchResult:
    """固定题序的便捷入口：order 是 (90,) 或 (>=k_max,) 的 1-based 题号序列。"""
    from .policies import FixedOrderPolicy

    pol = FixedOrderPolicy(order, name=kwargs.pop("name", "fixed"))
    return run_batch(env, ids, pol, k_max, **kwargs)


# ==========================================================================
# Trajectory
# ==========================================================================
@dataclass
class Trajectory:
    """逐受测者一条轨迹（规范 2.3）。写入 `outputs/_traces/`，不入库。"""

    uid: str
    row: int
    split: str
    strategy: str
    policy_route: str
    k_max: int
    n_asked: int
    stop_step: int
    stop_reason: str
    items: list[int]
    answers: list[int]
    p_trace: list[float] | None
    p_final: float | None
    pred: int | None
    y_true: int
    group_true: str
    total_true: int
    pst_true: int
    pattern_hash: str
    missed: bool | None
    false_alarm: bool | None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["risk_trace"] = (
            None if self.p_trace is None else [min(v, 1.0 - v) for v in self.p_trace]
        )
        return d


def _uid(pattern_hash: str, row: int) -> str:
    return hashlib.sha256(f"{pattern_hash}|{row}".encode()).hexdigest()[:12]


def make_trajectories(
    env: SequentialEnv,
    res: BatchResult,
    *,
    strategy: str,
    policy_route: str = "pure_data",
    meta: dict | None = None,
) -> list[Trajectory]:
    post = env.post_hoc(res.state)
    out: list[Trajectory] = []
    for i in range(res.n):
        rec = res.record(i)
        y = int(post["y"][i])
        pred = rec.get("pred")
        out.append(
            Trajectory(
                uid=_uid(str(post["pattern_hash"][i]), int(res.ids[i])),
                row=int(res.ids[i]),
                split=env.split,
                strategy=strategy,
                policy_route=policy_route,
                k_max=int(rec["k_max"]),
                n_asked=int(rec["n_asked"]),
                stop_step=int(rec["stop_step"]),
                stop_reason=str(rec["stop_reason"]),
                items=rec["items"],
                answers=rec["answers"],
                p_trace=rec.get("p_trace"),
                p_final=rec.get("p_final"),
                pred=pred,
                y_true=y,
                group_true=str(post["group"][i]),
                total_true=int(post["total"][i]),
                pst_true=int(post["pst"][i]),
                pattern_hash=str(post["pattern_hash"][i]),
                missed=None if pred is None else bool(y == 1 and pred == 0),
                false_alarm=None if pred is None else bool(y == 0 and pred == 1),
                meta=dict(meta or {}),
            )
        )
    return out


def write_traces(
    env: SequentialEnv,
    res: BatchResult,
    *,
    run: str,
    strategy: str,
    policy_route: str = "pure_data",
    tag: str | None = None,
    path: str | Path | None = None,
    meta: dict | None = None,
    append: bool = True,
) -> Path:
    """把逐人轨迹写成 JSONL。**只允许落在不入库目录**（隐私硬闸）。

    `append=True`（默认）用于同一 run 下多次追加；重复跑同一实验请传
    `append=False`，否则会重复计数。
    """
    out = C.assert_private_path(Path(path) if path else C.trace_path(run, tag or strategy))
    trajs = make_trajectories(env, res, strategy=strategy, policy_route=policy_route, meta=meta)
    with out.open("a" if append else "w", encoding="utf-8") as fh:
        for t in trajs:
            fh.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
    return out


def read_traces(path: str | Path) -> list[dict]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
