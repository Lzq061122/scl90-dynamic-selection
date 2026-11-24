"""题序策略（规范 2.5）：6 类基线 + 1 个规则参照。

命名强制（规范 0.6，禁止简称）
-----------------------------
`original_order` / `random` / `fixed_high_value` / `static_greedy` /
`dynamic_greedy` / `historical_rl` / `rule_aware_ref`
——禁止写 `greedy` / `Greedy`，禁止把 static 与 dynamic 混称。

硬约束
------
1. 策略只能读 `observe(state)` 的返回（已答题号 / 分数 / 掩码）。
2. `fixed_high_value` 与 `static_greedy` **只能用训练集**生成：`build()` 内部
   断言传入行都属于 `ds.split == 'train'`，且在 `outputs/cache/` 落盘可复核的
   生成记录（种子、行数、算法）。
3. `historical_rl` 先核查可复现性；不可靠时 `status() == 'not_comparable'`，
   `build()` 直接抛 `PolicyUnavailableError`，**不允许**拿未验证数字填表。

用法
----
>>> from exp02 import policies
>>> p = policies.FixedHighValuePolicy.build(ds)      # train-only
>>> p.order()[:10]                                  # 1-based 题号序列
>>> pol = policies.build("dynamic_greedy", ds=ds, probe=probe)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import config as C
from . import data as D


class PolicyUnavailableError(RuntimeError):
    """策略在当前仓库状态下无法可靠复现。"""


# ==========================================================================
# 基类
# ==========================================================================
class Policy:
    """题序策略基类。子类只实现 `next_item(obs)`（固定题序也走这条路径）。"""

    name: str = "policy"
    kind: str = "fixed"          # 'fixed' | 'dynamic'
    route: str = "pure_data"     # 'pure_data' | 'rule_informed'

    def reset(self, n: int) -> None:      # noqa: ARG002
        return None

    def next_item(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def order(self) -> np.ndarray:
        raise NotImplementedError(f"{self.name} 不是固定题序")

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "route": self.route,
            "label_zh": C.POLICY_LABELS_ZH.get(self.name, ""),
        }


class FixedOrderPolicy(Policy):
    """所有固定题序的公共实现：按 n_asked 取共享题序的下一位。"""

    kind = "fixed"

    def __init__(self, order, name: str, route: str = "pure_data"):
        arr = np.asarray(order, dtype=np.int64).ravel()
        if arr.size == 0:
            raise ValueError("空题序")
        # 短题序（如 static_greedy 只生成到 40）用原始顺序补齐到 90，保证不重复
        if arr.size < C.N_ITEMS:
            used = set(arr.tolist())
            tail = [j for j in range(1, C.N_ITEMS + 1) if j not in used]
            arr = np.concatenate([arr, np.asarray(tail, dtype=np.int64)])
        if arr.size != C.N_ITEMS or np.unique(arr).size != C.N_ITEMS:
            raise ValueError(f"{name}: 题序必须是 1..{C.N_ITEMS} 的一个排列")
        if arr.min() < 1 or arr.max() > C.N_ITEMS:
            raise ValueError(f"{name}: 题号越界")
        self._order = arr.astype(np.int16)
        self.name = name
        self.route = route

    def order(self) -> np.ndarray:
        return self._order.copy()

    def next_item(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        n = int(obs["n_asked"].shape[0])
        k = np.clip(obs["n_asked"].astype(np.int64), 0, C.N_ITEMS - 1)
        nxt = self._order[k].astype(np.int64)
        bad = obs["answered"][np.arange(n), nxt - 1]
        if bad.any():                       # 理论上不会发生；安全兜底
            for i in np.where(bad)[0]:
                rem = np.where(~obs["answered"][i])[0]
                if rem.size == 0:
                    raise RuntimeError("该受测者已答满 90 题")
                nxt[i] = int(rem[0]) + 1
        return nxt


# ==========================================================================
# 1. original_order
# ==========================================================================
class OriginalOrderPolicy(FixedOrderPolicy):
    def __init__(self) -> None:
        super().__init__(np.arange(1, C.N_ITEMS + 1), C.ORIGINAL_ORDER)


# ==========================================================================
# 2. random
# ==========================================================================
class RandomPolicy(Policy):
    """每受测者一条独立随机排列（固定 seed，seed 必须记录在产物里）。"""

    kind = "fixed"

    def __init__(self, seed: int = 0):
        self.name = C.RANDOM
        self.seed = int(seed)
        self._perm: np.ndarray | None = None
        self._n = -1

    def reset(self, n: int) -> None:
        rng = np.random.default_rng(self.seed)
        self._perm = np.stack([rng.permutation(C.N_ITEMS) + 1 for _ in range(n)]).astype(np.int16)
        self._n = n

    def order(self) -> np.ndarray:
        raise NotImplementedError("random 没有共享题序；请用 trajectories/perm 记录")

    def next_item(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        n = int(obs["n_asked"].shape[0])
        if self._perm is None or self._n != n:
            self.reset(n)
        k = np.clip(obs["n_asked"].astype(np.int64), 0, C.N_ITEMS - 1)
        nxt = self._perm[np.arange(n), k].astype(np.int64)
        bad = obs["answered"][np.arange(n), nxt - 1]
        if bad.any():
            for i in np.where(bad)[0]:
                rem = np.where(~obs["answered"][i])[0]
                nxt[i] = int(rem[0]) + 1
        return nxt

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d["seed"] = self.seed
        return d


# ==========================================================================
# 3. fixed_high_value（训练集单题 AUC 降序）
# ==========================================================================
def item_auc_ranking(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """单题 AUC（朝向正类取 max(a, 1-a)）降序的题号索引（0-based）。"""
    from exp01.stats import auc_score

    aucs = np.asarray([auc_score(X[:, j], y) for j in range(X.shape[1])], dtype=float)
    scores = np.where(np.isfinite(aucs), np.maximum(aucs, 1.0 - aucs), 0.5)
    return np.argsort(-scores, kind="stable")


class FixedHighValuePolicy(FixedOrderPolicy):
    def __init__(self, order, provenance: dict | None = None):
        super().__init__(order, C.FIXED_HIGH_VALUE)
        self.provenance = dict(provenance or {})

    @classmethod
    def build(
        cls,
        ds: D.Dataset,
        split: str = "train",
        seed: int = C.SPLIT_SEED,
        cache: bool = True,
    ) -> "FixedHighValuePolicy":
        ids = np.where(ds.split == split)[0]
        if not bool(np.all(ds.split[ids] == "train")):
            raise PermissionError("fixed_high_value 只能用训练集生成")
        X, y = ds.X[ids], ds.y[ids]
        rank = item_auc_ranking(X, y) + 1
        prov = {
            "policy": C.FIXED_HIGH_VALUE,
            "built_from": "train",
            "n_train": int(ids.size),
            "seed": int(seed),
            "n_items": int(C.N_ITEMS),
            "first10": [int(v) for v in rank[:10]],
            "no_val_test_used": True,
        }
        if cache:
            C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            (C.CACHE_DIR / f"fixed_high_value_seed{seed}.json").write_text(
                json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return cls(rank, prov)


# ==========================================================================
# 4. static_greedy（p3c.orders.greedy_order，训练集一次性生成）
# ==========================================================================
def build_static_greedy_order(
    ds: D.Dataset,
    k_max: int = C.BUDGET_MAX,
    seed: int = C.SPLIT_SEED,
    force: bool = False,
) -> tuple[np.ndarray, dict]:
    """训练集内部再切分后贪心前向选择，返回 (1-based 题序, provenance)。

    代价说明：每步要枚举剩余题并各拟合一次逻辑回归，
    `k_max=40` 约 3.6k 次拟合（分钟级）。结果缓存在 `outputs/cache/`。
    """
    from p3c.orders import greedy_order

    key = f"static_greedy_seed{seed}_k{k_max}.json"
    path = C.CACHE_DIR / key
    if path.exists() and not force:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(obj["order"], dtype=np.int64), obj

    ids = np.where(ds.split == "train")[0]
    if not bool(np.all(ds.split[ids] == "train")):
        raise PermissionError("static_greedy 只能用训练集生成")
    order, history = greedy_order(ds.X[ids], ds.y[ids], k_max=k_max, seed=seed)
    prov = {
        "policy": C.STATIC_GREEDY,
        "built_from": "train",
        "n_train": int(ids.size),
        "seed": int(seed),
        "k_max": int(k_max),
        "source": "p3c.orders.greedy_order",
        "order": [int(v) for v in order],
        "history_balanced_accuracy": [float(v) for v in history],
        "no_val_test_used": True,
    }
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")
    return np.asarray(order, dtype=np.int64), prov


class StaticGreedyPolicy(FixedOrderPolicy):
    def __init__(self, order, provenance: dict | None = None):
        super().__init__(order, C.STATIC_GREEDY)
        self.provenance = dict(provenance or {})

    @classmethod
    def build(
        cls,
        ds: D.Dataset,
        k_max: int = C.BUDGET_MAX,
        seed: int = C.SPLIT_SEED,
        force: bool = False,
    ) -> "StaticGreedyPolicy":
        order, prov = build_static_greedy_order(ds, k_max=k_max, seed=seed, force=force)
        return cls(order, prov)


# ==========================================================================
# 5. dynamic_greedy（按当前状态实时选下一题，单步期望分类收益）
# ==========================================================================
class DynamicGreedyPolicy(Policy):
    """单步期望分类收益最大化的动态选题。

    收益定义与 `probe.MaskedProbe.gain` 一致：
        gain(j) = L(p) − Σ_v P(x_j=v | 已答) · L(p_after(j,v)),  L(p)=min(p,1−p)
    候选题默认限制在 `pool` 个（按与已答题的互信息和排序），与 p3c 的
    CANDIDATE_POOL 同构；`pool=None` 表示全 90 题候选（慢）。
    """

    kind = "dynamic"

    def __init__(self, probe, pool: int | None = 25, seed: int = C.SPLIT_SEED):
        if probe is None:
            raise ValueError("dynamic_greedy 需要一个 probe")
        self.name = C.DYNAMIC_GREEDY
        self.probe = probe
        self.pool = pool
        self.seed = int(seed)

    def next_item(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(self.probe.greedy_choice(obs, pool=self.pool), dtype=np.int64).ravel()


# ==========================================================================
# 6. historical_rl（先核查可复现性；不可靠 → not_comparable）
# ==========================================================================
_HISTORICAL_RL_STATUS: dict[str, Any] = {
    "policy": C.HISTORICAL_RL,
    "status": C.NOT_COMPARABLE,
    "checked_on": "2026-11-24",
    "checked_tree": "research/round2-exp01r-exp02（工作树）",
    "evidence": [
        "本工作树**没有** phase3_policy_learning/ 目录；该目录只存在于分支 "
        "dev/phase3-constrained-replay（`git ls-tree -r --name-only dev/phase3-constrained-replay`）。",
        "该分支 phase3_policy_learning/README.md 首句明写："
        "『不训练 RL/DQN，不做正式多折或大规模搜索』；src/p3/real_protocol.py 的 "
        "training_authorized 固定为 false，只做零更新回放。",
        "唯一真正跑过训练的是 src/p3/toy.py 的表格 Q-learning，且只在 3 题二值合成任务"
        "（XOR / 简单控制）上；SYNTHETIC_VALUE_a29c49b.md 写明『不读 analysis_ready.csv』。",
        "该合成任务的奖励是手设的（每题 −0.01、错判终止 −1），不是 SCL-90 的 "
        "λ_FN/λ_FP/c 口径；状态空间 3 题二值、动作 3 ASK+2 STOP，与 90 题 0–4 量表"
        "不可映射，无法在本轮预算 K/L 上给出可比数字。",
        "该分支自留证据 reviews/Q_INDEPENDENCE_f1a462d.json 显示实现的 q 与经验条件分布"
        "不符（0.9412 vs 0.8000），连合成结果本身也不构成可靠参照。",
    ],
    "consequence": (
        "在任何表格里 historical_rl 只能以 not_comparable 出现，并附本 status；"
        "禁止引用历史报告中的任何 RL 数字，禁止用 0 或占位数字参与比较或绘图。"
    ),
}


def historical_rl_status() -> dict[str, Any]:
    return json.loads(json.dumps(_HISTORICAL_RL_STATUS, ensure_ascii=False))


def not_comparable_row(extra: dict | None = None) -> dict[str, Any]:
    """给成员填表用的一行占位：所有指标列留 NaN，status=not_comparable。"""
    row = {
        "policy": C.HISTORICAL_RL,
        "status": C.NOT_COMPARABLE,
        "reason": "见 policies.historical_rl_status()['evidence']",
    }
    row.update(extra or {})
    return row


class HistoricalRLPolicy(Policy):
    name = C.HISTORICAL_RL
    kind = "dynamic"

    def __init__(self, *args, **kwargs):        # noqa: ARG002
        raise PolicyUnavailableError(
            "historical_rl 不可比较：仓库历史 Q-learning/DQN 未在真实数据上训练过。"
            "见 policies.historical_rl_status()。"
        )


# ==========================================================================
# 7. rule_aware_ref（规则知情参照，单独报告）
# ==========================================================================
def rule_aware_order() -> np.ndarray:
    """按因子映射轮转的规则参照题序（不读任何数据）。

    逻辑：因子按题量升序轮转，每轮从每个因子取一题（因子内按题号升序），
    这样 9 个因子的均分能被最早稳定估计（C3 = 任一因子均分 ≥ 1），
    同时阳性题数（C2）是全量均匀抽样。最后追加不属于任何主因子的 7 题。
    这条路线用到了因子归属，属**规则知情**，不得与纯数据驱动结果混报。
    """
    factors = sorted(D.FACTOR_ITEMS, key=lambda k: (len(D.FACTOR_ITEMS[k]), k))
    out: list[int] = []
    depth = max(len(D.FACTOR_ITEMS[k]) for k in factors)
    for r in range(depth):
        for name in factors:
            items = D.FACTOR_ITEMS[name]
            if r < len(items):
                out.append(int(items[r]))
    out.extend(int(v) for v in sorted(D.OTHER_ITEMS))
    missing = [j for j in range(1, C.N_ITEMS + 1) if j not in out]
    out.extend(missing)                      # 理论上为空；兜底保证是排列
    return np.asarray(out, dtype=np.int64)


class RuleAwareRefPolicy(FixedOrderPolicy):
    def __init__(self) -> None:
        super().__init__(rule_aware_order(), C.RULE_AWARE_REF, route="rule_informed")


# ==========================================================================
# 注册表
# ==========================================================================
def build(name: str, **kwargs) -> Policy:
    """按名字构造策略。

    纯固定题序不需要额外参数；`dynamic_greedy` 需要 `probe=`；
    `fixed_high_value` / `static_greedy` 需要 `ds=`（train-only 生成）。
    """
    if name == C.ORIGINAL_ORDER:
        return OriginalOrderPolicy()
    if name == C.RANDOM:
        return RandomPolicy(seed=int(kwargs.pop("seed", 0)))
    if name == C.FIXED_HIGH_VALUE:
        ds = kwargs.pop("ds")
        return FixedHighValuePolicy.build(ds, seed=int(kwargs.pop("seed", C.SPLIT_SEED)))
    if name == C.STATIC_GREEDY:
        ds = kwargs.pop("ds")
        return StaticGreedyPolicy.build(
            ds,
            k_max=int(kwargs.pop("k_max", C.BUDGET_MAX)),
            seed=int(kwargs.pop("seed", C.SPLIT_SEED)),
        )
    if name == C.DYNAMIC_GREEDY:
        return DynamicGreedyPolicy(
            kwargs.pop("probe"), pool=kwargs.pop("pool", 25),
            seed=int(kwargs.pop("seed", C.SPLIT_SEED)),
        )
    if name == C.RULE_AWARE_REF:
        return RuleAwareRefPolicy()
    if name == C.HISTORICAL_RL:
        return HistoricalRLPolicy()
    raise KeyError(f"unknown policy: {name}")


def build_all(
    ds: D.Dataset,
    probe=None,
    seed: int = C.SPLIT_SEED,
    include=("original_order", "random", "fixed_high_value", "static_greedy", "dynamic_greedy",
             "rule_aware_ref"),
    with_historical: bool = True,
) -> tuple[dict[str, Policy], dict[str, Any]]:
    """一次构造全部策略；返回 (可用策略字典, 状态字典)。

    `historical_rl` 永远不出现在可用字典里，只在状态字典里以 not_comparable 出现。
    """
    out: dict[str, Policy] = {}
    status: dict[str, Any] = {C.HISTORICAL_RL: historical_rl_status() if with_historical else
                              {"status": "skipped"}}
    for name in include:
        try:
            out[name] = build(name, ds=ds, probe=probe, seed=seed)
            status[name] = {"status": C.OK}
        except PolicyUnavailableError as exc:
            status[name] = {"status": C.NOT_COMPARABLE, "reason": str(exc)}
    return out, status
