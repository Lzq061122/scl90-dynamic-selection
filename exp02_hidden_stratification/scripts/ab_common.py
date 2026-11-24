r"""EXP-02A / EXP-02B 共用工具（e02ab）。

只做四件事，不做统计判断（判断在各 a_* / b_* 脚本里）：

1. **上下文装配**：`build_ctx()` 一次性加载数据、分层表、探针（只在 `fit` 分区拟合）、
   备选分类器（HGB，仅用于"只换分类器"的受控对照）、三个分区的行号。
2. **回放封装**：`make_policy` / `run_cell` / `save_run` / `load_run`。
   所有回放都走 `exp02.env.run_batch`，策略与分类器只能读 `observe(state)`。
3. **聚类 bootstrap**：`boot_indices` 一次生成重抽样索引，全脚本共用同一套重抽样，
   保证不同指标 / 不同方法之间的区间与配对差可比较（同 `pattern_hash` 聚类）。
4. **落盘纪律**：`write_csv` 拒绝任何逐人字段（`record_id` / `pattern_hash` / `uid` /
   `row` / 90 题原答）；`write_private_jsonl` 只允许写 `outputs/_traces/` 或 `private/`。

约定
----
- 报告分区只用 `val`；阈值与校准只在 `calib` 上定；`test` 一律不读（留给 Lead 汇总）。
- 探针在 `fit`（train 的 70%）上拟合，`calib`（train 的 30%）只用于校准与定阈值，
  因此不存在"用评价分区定阈值"。
- 逐题轨迹 / 逐人反事实记录只写 `outputs/_traces/`（`.gitignore` 已排除）。

运行环境
--------
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
for _p in (str(EXP02_ROOT / "src"), str(REPO_ROOT / "exp01_intrinsic" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp01.stats import bh_fdr, cluster_bootstrap_indices  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402

K_MAX = C.BUDGET_MAX                      # 40：本轮固定题量上限
BUDGETS = tuple(C.BUDGETS_K)              # (5,10,15,20,30,40)
PRIMARY_SPEC = 0.90                       # 主特异度约束
SECONDARY_SPEC = 0.95
SPEC_MATCH_TOL = C.SPEC_MATCH_TOL         # ±1 个百分点
REPS = C.BOOTSTRAP_REPS
BOOT_SEED = C.BOOTSTRAP_SEED

POLICIES_A = (
    C.ORIGINAL_ORDER, C.RANDOM, C.FIXED_HIGH_VALUE,
    C.STATIC_GREEDY, C.DYNAMIC_GREEDY, C.RULE_AWARE_REF,
)
POLICIES_B = (C.FIXED_HIGH_VALUE, C.STATIC_GREEDY, C.DYNAMIC_GREEDY)
RANDOM_SEEDS = (20261021, 20261022, 20261023)

CACHE_SUB = C.CACHE_DIR / "ab"

FORBIDDEN_COLUMNS = {
    "record_id", "pattern_hash", "uid", "row", "idx", "ids",
    *[f"S{j}" for j in range(1, C.N_ITEMS + 1)],
}


# ==========================================================================
# 上下文
# ==========================================================================
@dataclass
class Ctx:
    ds: object
    strata: pd.DataFrame
    pr: object                     # MaskedProbe（主分类器，fit 分区训练）
    ids: dict                      # {'fit','calib','val'}
    hgb: object | None = None      # 备选分类器（只换分类器对照用）
    meta: dict = field(default_factory=dict)

    # 逐人派生量（事后标签；只用于评价/分层，绝不进策略或特征）
    @property
    def val_ids(self) -> np.ndarray:
        return self.ids["val"]

    def sub(self, split: str) -> pd.DataFrame:
        """分层表在某个分区的子表（行序与 ids[split] 一致）。"""
        return self.strata.iloc[self.ids[split]].reset_index(drop=True)


def build_ctx(with_hgb: bool = True, n_draws: int = 2, verbose: bool = True) -> Ctx:
    """装配上下文。探针只在 `fit` 上拟合（规范 2.6）。"""
    t0 = time.time()
    C.ensure_dirs()
    CACHE_SUB.mkdir(parents=True, exist_ok=True)
    ds = D.get_dataset()
    strata = D.build_strata(ds)
    ids = {
        "fit": D.split_view(ds, "fit"),
        "calib": D.split_view(ds, "calib"),
        "val": np.where(ds.split == "val")[0],
    }
    pr = Q.MaskedProbe.fit(ds, ids["fit"], seed=C.SPLIT_SEED, n_draws=n_draws)
    hgb = None
    if with_hgb:
        hgb = _fit_hgb(ds, ids["fit"], verbose=verbose)
    if verbose:
        print(f"[ctx] 数据 {len(ds)} 行；fit={ids['fit'].size} calib={ids['calib'].size} "
              f"val={ids['val'].size}；探针 n_features={pr.meta.get('n_features')}；"
              f"{time.time() - t0:.1f}s")
    return Ctx(
        ds=ds, strata=strata, pr=pr, ids=ids, hgb=hgb,
        meta={
            "split_seed": C.SPLIT_SEED,
            "probe": "MaskedProbe(logit) fit on 'fit'",
            "probe_meta": dict(pr.meta),
            "n_draws": int(n_draws),
            "flip_distance": D.flip_distance_status(),
            "hard_positive_n_all": int(strata.attrs["hard_positive_n"]),
            "hard_fd_threshold": float(strata.attrs["hard_fd_threshold"]),
            "views": D.view_counts(ds),
        },
    )


def _fit_hgb(ds, ids, verbose: bool = True):
    """备选分类器（HGB，p3c 冻结超参）。只用于「只换分类器」的受控对照。

    与主探针吃同一份 `observe(state)['scores']`（NaN 矩阵），因此两组之间的
    唯一差别就是分类器本身。
    """
    try:
        from p3c.models import fit_model  # type: ignore
    except Exception as exc:                                  # pragma: no cover
        if verbose:
            print(f"[ctx] HGB 不可用（{exc}）——只换分类器对照将跳过")
        return None
    m = fit_model("hgb", ds.X[ids], ds.y[ids], C.SPLIT_SEED)
    if verbose:
        print("[ctx] HGB 备选分类器已拟合（p3c.PR_MODEL_PARAMS，NaN 原生）")
    return m


class HGBAdapter:
    """把 `p3c.models.MaskedModel` 适配成 `predict_obs(obs)` 接口。"""

    name = "hgb"

    def __init__(self, model):
        self.model = model

    def predict_obs(self, obs):
        return np.asarray(self.model.predict_masked(obs["scores"]), dtype=float).ravel()


# ==========================================================================
# 策略与回放
# ==========================================================================
def make_policy(name: str, ctx: Ctx, seed: int = C.SPLIT_SEED, probe=None):
    return P.build(name, ds=ctx.ds, probe=ctx.pr if probe is None else probe, seed=seed,
                   k_max=K_MAX)


@dataclass
class Run:
    """一次批量回放的结果（只保留分析需要的数组）。"""

    ids: np.ndarray
    items: np.ndarray
    answers: np.ndarray
    p: np.ndarray | None
    stop_step: np.ndarray
    stop_reason: np.ndarray
    n_asked: np.ndarray
    policy: str
    split: str
    seed: int
    k_max: int
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.ids.size)

    def p_at(self, k: int) -> np.ndarray:
        if self.p is None:
            raise ValueError("该 Run 未记录概率轨迹")
        return self.p[:, k].copy()

    def pred_at(self, k: int, threshold: float) -> np.ndarray:
        return (self.p_at(k) >= float(threshold)).astype(int)


def run_cell(
    ctx: Ctx,
    split: str,
    policy_name: str,
    *,
    k_max: int = K_MAX,
    seed: int = C.SPLIT_SEED,
    probe=None,
    stop_fn=None,
    meta: dict | None = None,
    ids=None,
) -> tuple[Run, object]:
    """在某个分区上做一次批量回放；返回 (Run, BatchResult)。

    `split` 可以是 `train`/`val`/`test`，也可以是 train 内部视图 `fit`/`calib`
    （`SequentialEnv` 只认三个正式分区，视图分区一律以 `train` 构造环境 + 显式 ids）。
    """
    env_split = split if split in C.SPLIT_NAMES else "train"
    e = E.SequentialEnv(ctx.ds, env_split)
    use_ids = ctx.ids[split] if ids is None else np.asarray(ids)
    pr = ctx.pr if probe is None else probe
    pol = make_policy(policy_name, ctx, seed=seed, probe=pr if policy_name != C.DYNAMIC_GREEDY
                      else ctx.pr)
    res = E.run_batch(e, use_ids, pol, k_max=k_max, probe=pr, stop_fn=stop_fn,
                      meta=dict(meta or {}))
    run = Run(
        ids=use_ids.copy(),
        items=res.items.copy(),
        answers=res.answers.copy(),
        p=None if res.p is None else res.p.copy(),
        stop_step=res.stop_step.copy(),
        stop_reason=np.asarray(res.stop_reason, dtype=object),
        n_asked=res.n_asked.copy(),
        policy=policy_name,
        split=split,
        seed=int(seed),
        k_max=int(k_max),
        meta=dict(meta or {}),
    )
    return run, res


def run_tag(policy: str, split: str, seed: int, k_max: int, extra: str = "") -> str:
    tag = f"{policy}__{split}__s{seed}__k{k_max}"
    return f"{tag}__{extra}" if extra else tag


def save_run(run: Run, name: str | None = None) -> Path:
    name = name or run_tag(run.policy, run.split, run.seed, run.k_max,
                           str(run.meta.get("tag", "")))
    path = C.assert_private_path(CACHE_SUB / f"{name}.npz")
    payload = dict(
        ids=run.ids, items=run.items, answers=run.answers,
        stop_step=run.stop_step, n_asked=run.n_asked,
        stop_reason=np.asarray(run.stop_reason, dtype="<U32"),
        meta=np.asarray([json.dumps({
            "policy": run.policy, "split": run.split, "seed": run.seed,
            "k_max": run.k_max, **run.meta}, ensure_ascii=False)]),
    )
    if run.p is not None:
        payload["p"] = run.p
    np.savez_compressed(path, **payload)
    return path


def load_run(name: str) -> Run:
    path = CACHE_SUB / f"{name}.npz"
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"][0]))
    return Run(
        ids=z["ids"], items=z["items"], answers=z["answers"],
        p=z["p"] if "p" in z else None,
        stop_step=z["stop_step"], stop_reason=np.asarray(z["stop_reason"], dtype=object),
        n_asked=z["n_asked"],
        policy=meta["policy"], split=meta["split"], seed=int(meta["seed"]),
        k_max=int(meta["k_max"]),
        meta={k: v for k, v in meta.items() if k not in ("policy", "split", "seed", "k_max")},
    )


# ==========================================================================
# 校准与阈值（只在 calib 上定）
# ==========================================================================
def fit_platt_per_k(y: np.ndarray, p_mat: np.ndarray, ks=(1,)) -> dict[int, Q.PlattCalibrator]:
    """每个 k 一个 Platt 校准器（`p_mat[:, k]` 是第 k 题后的概率）。"""
    out = {}
    for k in ks:
        pc = Q.PlattCalibrator().fit(p_mat[:, k], y)
        out[int(k)] = pc
    return out


def fit_platt_global(y: np.ndarray, p_mat: np.ndarray, k_from: int = 1, k_to: int | None = None):
    """跨步长池化的单个校准器（早停后 k 逐人不同，必须有统一尺度的概率）。"""
    k_to = p_mat.shape[1] - 1 if k_to is None else k_to
    block = p_mat[:, k_from:k_to + 1].ravel()
    yb = np.repeat(np.asarray(y, dtype=int), k_to - k_from + 1)
    ok = np.isfinite(block)
    return Q.PlattCalibrator().fit(block[ok], yb[ok])


def apply_platt(cal: Q.PlattCalibrator, p_mat: np.ndarray) -> np.ndarray:
    """逐列应用校准器，返回同形状矩阵。"""
    out = np.full(p_mat.shape, np.nan, dtype=float)
    for k in range(p_mat.shape[1]):
        col = p_mat[:, k]
        ok = np.isfinite(col)
        if ok.any():
            out[ok, k] = cal.transform(col[ok])
    return out


def threshold_spec(y_cal: np.ndarray, score_cal: np.ndarray, spec: float) -> dict:
    return V.threshold_for_specificity(y_cal, score_cal, spec)


# ==========================================================================
# 聚类 bootstrap（一次生成，全脚本共用）
# ==========================================================================
def boot_indices(clusters, reps: int = REPS, seed: int = BOOT_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [np.asarray(ix, dtype=np.int64) for ix in cluster_bootstrap_indices(
        np.asarray(clusters, dtype=object), rng, int(reps))]


def ci_percentile(vals, alpha: float = C.ALPHA) -> tuple[float, float]:
    v = np.asarray([x for x in np.asarray(vals, dtype=float) if np.isfinite(x)], dtype=float)
    if v.size < 20:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def boot_multiplicity(boot: list[np.ndarray], n: int) -> np.ndarray:
    """把重抽样索引压成 (B, n) 的多重性矩阵：M[b, i] = 第 b 轮第 i 行被抽中的次数。

    有了它就只需一次矩阵乘法就能算任意"加权均值"型指标的 bootstrap 分布，
    不必对 1000 次重抽样各写一个 Python 循环（亚组细分表有几百个 mask）。
    """
    M = np.zeros((len(boot), n), dtype=np.float32)
    for b, ix in enumerate(boot):
        np.add.at(M[b], ix, 1.0)
    return M


def boot_rate(M: np.ndarray, preds: np.ndarray, mask) -> np.ndarray:
    """(R, B) 的"在 mask 上的预测阳性率"bootstrap 分布。

    preds : (R, n) 0/1；mask : (n,) 0/1（如"该组阳性"）
    返回 (R, B)，denom 为 0 的轮次为 NaN。
    """
    P = np.asarray(preds, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32).ravel()
    den = M @ m                                     # (B,)
    num = M @ (P * m[None, :]).T                    # (B, R)
    out = np.full((P.shape[0], M.shape[0]), np.nan, dtype=float)
    ok = den > 0
    if ok.any():
        out[:, ok] = (num[ok] / den[ok, None]).T
    return out

def p_from_boot(vals, null: float = 0.0) -> float:
    """百分位双尾 p（以 0 为原假设中心）。"""
    v = np.asarray([x for x in np.asarray(vals, dtype=float) if np.isfinite(x)], dtype=float)
    if v.size < 20:
        return float("nan")
    return float(min(1.0, 2 * min((v <= null).mean(), (v >= null).mean())))


def boot_metric_table(
    preds: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    boot: list[np.ndarray],
    groups=None,
) -> dict:
    """对一批预测做聚类 bootstrap：总体 recall / specificity / 各主要亚组 recall。

    preds : (R, n) 每个"方法×预算"一行
    返回 {'recall': (R,B), 'specificity': (R,B), 'sub': {g: (R,B)}}
    """
    y = np.asarray(y).astype(int)
    pos = y == 1
    neg = ~pos
    R = preds.shape[0]
    B = len(boot)
    rec = np.full((R, B), np.nan)
    spe = np.full((R, B), np.nan)
    groups = list(C.PRIMARY_GROUPS) if groups is None else list(groups)
    sub = {g: np.full((R, B), np.nan) for g in groups}
    gmasks = {g: (group == g) & pos for g in groups}
    for b, ix in enumerate(boot):
        yb = y[ix]
        pb = pos[ix]
        nb = neg[ix]
        P = preds[:, ix]
        if pb.any():
            rec[:, b] = P[:, pb].mean(axis=1)
        if nb.any():
            spe[:, b] = 1.0 - P[:, nb].mean(axis=1)
        gb = group[ix]
        for g in groups:
            m = (gb == g) & (yb == 1)
            if m.any():
                sub[g][:, b] = P[:, m].mean(axis=1)
    return {"recall": rec, "specificity": spe, "sub": sub,
            "point_recall": preds[:, pos].mean(axis=1) if pos.any() else np.full(R, np.nan),
            "point_spec": 1.0 - preds[:, neg].mean(axis=1) if neg.any() else np.full(R, np.nan)}


# ==========================================================================
# 落盘
# ==========================================================================
def write_csv(df: pd.DataFrame, path, *, index: bool = False) -> Path:
    """写可入库的聚合 CSV：先检查没有逐人字段，再落盘。"""
    cols = {str(c) for c in df.columns}
    bad = cols & FORBIDDEN_COLUMNS
    if bad:
        raise PermissionError(f"{path} 含逐人字段 {sorted(bad)}，禁止写入入库路径")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=index, encoding="utf-8-sig")
    return p


def write_private_jsonl(records, path) -> Path:
    p = C.assert_private_path(Path(path))
    with p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def write_json(obj, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default),
                 encoding="utf-8")
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def gate(n: int) -> str:
    return V.n_gate(int(n))


def worst_group_recall_checked(df: pd.DataFrame, groups=C.PRIMARY_GROUPS,
                              min_n: int = C.MIN_N_INFER) -> dict:
    """显式样本量门槛的最差主要亚组召回，并与 `evaluate.worst_group_recall` 对拍。

    r-seq 报告了 `evaluate.worst_group_recall` 的一个实现缺陷：当 df 里没有
    `positives` 列时，L183 的过滤条件整段被跳过，小样本亚组会被当成"最差亚组"
    而不报错。这里做两件事：
      1. 自己按 `positives >= min_n` 过滤一遍（缺列直接报错，不静默跳过）；
      2. 与 evaluate 的返回值逐项对拍，不一致就抛错（防止上游静默改行为）。
    """
    if "positives" not in df.columns:
        raise KeyError("df 缺 positives 列：evaluate.worst_group_recall 的门槛会静默失效")
    sub = df[df["group"].isin(tuple(groups))]
    sub = sub[sub["positives"] >= min_n]
    mine = {
        "worst_recall": float(sub["recall"].min()) if len(sub) else float("nan"),
        "worst_group": str(sub.loc[sub["recall"].idxmin(), "group"]) if len(sub) else None,
        "n_groups_used": int(len(sub)),
        "min_n": int(min_n),
    }
    ref = V.worst_group_recall(df, groups=groups, min_n=min_n)
    # 参与取 min 的组名（evaluate v1.1.1 新增字段）。写进表里，
    # "最差亚组只有这几组可比"这件事在表内自证，而不是只给一个 n_groups_used=2。
    mine["groups_used"] = ";".join(sorted(str(v) for v in ref.get("groups_used", [])))
    mine["gate_metric"] = str(ref.get("gate_metric", ""))
    same_n = int(ref.get("n_groups_used", -1)) == mine["n_groups_used"]
    same_v = bool(np.isclose(float(ref.get("worst_recall", np.nan)),
                             mine["worst_recall"], equal_nan=True))
    if not (same_n and same_v):
        raise AssertionError(
            "worst_group_recall 与显式门槛不一致（evaluate.py 版本行为可能已变）："
            f"evaluate={ref} / 显式={mine}")
    return mine


def add_fdr(df: pd.DataFrame, p_col: str = "p_value", q_col: str = "q_bh") -> pd.DataFrame:
    out = df.copy()
    if p_col in out.columns:
        out[q_col] = bh_fdr(out[p_col].to_numpy(dtype=float))
    return out


def fmt(x, nd: int = 3) -> str:
    try:
        v = float(x)
    except Exception:
        return str(x)
    if not np.isfinite(v):
        return "NaN"
    return f"{v:.{nd}f}"


# ==========================================================================
# 分区描述（各 SUMMARY 的「数据可用性」一节直接引用）
# ==========================================================================
def partition_report(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for split in ("fit", "calib", "val"):
        ids = ctx.ids[split]
        st = ctx.strata.iloc[ids]
        hashes = np.asarray(ctx.ds.pattern_hash[ids], dtype=object)
        for g, part in st.groupby("group"):
            m = (st["group"] == g).to_numpy()
            rows.append({
                "info_scope": "answered_k",
                "split": split, "group": g, "N": int(len(part)),
                "positives": int(part["y"].sum()),
                "hard_positive": int(part["hard_positive"].sum()),
                "hard_near_boundary": int(part["hard_near_boundary"].sum()),
                "n_clusters": int(pd.unique(hashes[m]).size),
                "gate_positive": gate(int(part["y"].sum())),
            })
    return pd.DataFrame(rows).sort_values(["split", "group"]).reset_index(drop=True)

# ==========================================================================
# 簇水平随机化检验（互斥两组的差；不用百分位 bootstrap 当 p）
# ==========================================================================
def cluster_perm_p(clusters, hits, mask_a, mask_b, *, reps: int = 500,
                   seed: int = BOOT_SEED) -> dict:
    """两组**互斥**（整簇归属一组）时，重排整簇的 A/B 归属得到 p。

    `p_boot_descriptive` 在分布不跨零时恒为 0（r-seq C9e），不能当 p 用；
    互斥两组的对比也没有 McNemar。这里给出簇水平随机化检验的 p。
    """
    cl = np.asarray(clusters, dtype=object)
    uniq, inv = np.unique(cl, return_inverse=True)
    U = uniq.size
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    h = np.asarray(hits, dtype=float)
    n_a = np.bincount(inv[a], minlength=U).astype(float)
    h_a = np.bincount(inv[a], weights=h[a], minlength=U)
    n_b = np.bincount(inv[b], minlength=U).astype(float)
    h_b = np.bincount(inv[b], weights=h[b], minlength=U)
    used = (n_a + n_b) > 0
    n = (n_a + n_b)[used]
    hh = (h_a + h_b)[used]
    is_a = (n_a[used] > 0)

    def _stat(sel):
        den_a = n[sel].sum()
        den_b = n[~sel].sum()
        if den_a <= 0 or den_b <= 0:
            return np.nan
        return hh[sel].sum() / den_a - hh[~sel].sum() / den_b

    point = _stat(is_a)
    k = int(is_a.sum())
    rng = np.random.default_rng(seed)
    if k == 0 or k == n.size:
        return {"point": float(point), "p_perm": float("nan"), "reps": 0,
                "n_clusters": int(n.size)}
    sel = np.zeros((reps, n.size), dtype=bool)
    idx = np.argpartition(rng.random((reps, n.size)), k - 1, axis=1)[:, :k]
    np.put_along_axis(sel, idx, True, axis=1)
    vals = np.array([_stat(sel[r]) for r in range(reps)], dtype=float)
    valid = vals[np.isfinite(vals)]
    p = (np.sum(np.abs(valid) >= abs(point)) + 1) / (valid.size + 1) if valid.size else np.nan
    return {"point": float(point), "p_perm": float(p), "reps": int(valid.size),
            "n_clusters": int(n.size)}


def mh_perm_p(clusters, hits, mask_a, mask_b, strata, *, reps: int = 500,
              seed: int = BOOT_SEED) -> dict:
    """分层（Mantel–Haenszel 加权）风险差的簇水平随机化检验。

    `strata` 为每行的分层标签（整簇内恒定：分层量来自完整答卷，同簇同值）。
    把所有 A∪B 的簇按"随机选 k 个当作 A"重排，重算 MH 池化差，得到 p。
    """
    cl = np.asarray(clusters, dtype=object)
    uniq, inv = np.unique(cl, return_inverse=True)
    U = uniq.size
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    h = np.asarray(hits, dtype=float)
    sel_rows = a | b
    lab = np.asarray(strata, dtype=object)
    levels = [lv for lv in pd.unique(lab[sel_rows])]
    S = len(levels)
    if S == 0:
        return {"point": np.nan, "p_perm": np.nan, "reps": 0, "n_strata": 0}

    Z = np.zeros((U, S), dtype=float)
    n_vec = np.zeros(U, dtype=float)
    h_vec = np.zeros(U, dtype=float)
    a_vec = np.zeros(U, dtype=bool)
    for s, lv in enumerate(levels):
        m = sel_rows & (lab == lv)
        zz = np.bincount(inv[m], minlength=U).astype(float)
        Z[:, s] = zz
    n_vec = Z.sum(axis=1)
    h_vec = np.bincount(inv[sel_rows], weights=h[sel_rows], minlength=U)
    a_vec = np.bincount(inv[a], minlength=U) > 0
    used = n_vec > 0
    Z, n_vec, h_vec, a_vec = Z[used], n_vec[used], h_vec[used], a_vec[used]
    N_A = (Z * a_vec[:, None]).sum(axis=0)
    H_A = (Z * (a_vec * h_vec)[:, None]).sum(axis=0)
    N_tot = Z.sum(axis=0)
    H_tot = (Z * h_vec[:, None]).sum(axis=0)
    N_B = N_tot - N_A
    H_B = H_tot - H_A
    w = N_A * N_B / np.maximum(N_A + N_B, 1e-9)
    ok = (N_A > 0) & (N_B > 0)
    if not ok.any():
        return {"point": np.nan, "p_perm": np.nan, "reps": 0, "n_strata": S}
    diff = np.where(ok, H_A / np.maximum(N_A, 1e-9) - H_B / np.maximum(N_B, 1e-9), 0.0)
    point = float((w * diff)[ok].sum() / w[ok].sum())

    k = int(a_vec.sum())
    rng = np.random.default_rng(seed)
    if k == 0 or k == a_vec.size:
        return {"point": point, "p_perm": float("nan"), "reps": 0, "n_strata": S}
    sel = np.zeros((reps, a_vec.size), dtype=bool)
    idx = np.argpartition(rng.random((reps, a_vec.size)), k - 1, axis=1)[:, :k]
    np.put_along_axis(sel, idx, True, axis=1)
    A = sel.astype(float)
    NA = A @ Z
    HA = A @ (Z * h_vec[:, None])
    NB = N_tot[None, :] - NA
    HB = H_tot[None, :] - HA
    W = NA * NB / np.maximum(NA + NB, 1e-9)
    okp = (NA > 0) & (NB > 0)
    D = np.where(okp, HA / np.maximum(NA, 1e-9) - HB / np.maximum(NB, 1e-9), 0.0)
    num = (W * D * okp).sum(axis=1)
    den = (W * okp).sum(axis=1)
    vals = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    valid = vals[np.isfinite(vals)]
    p = (np.sum(np.abs(valid) >= abs(point)) + 1) / (valid.size + 1) if valid.size else np.nan
    return {"point": point, "p_perm": float(p), "reps": int(valid.size), "n_strata": S}
