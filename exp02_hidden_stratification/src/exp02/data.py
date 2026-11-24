"""数据层：复用 exp01 冻结数据 + flip_distance 接口 + 分层构造。

对外接口
--------
`get_dataset(seed=SPLIT_SEED)`          直接转发 `exp01.data.get_dataset`（只读、SHA 校验）
`flip_distance_status()`                 flip_distance 可用性状态（ok / degraded + 原因）
`get_flip_distance(ds)`                  (n,) float，不可用时全 NaN
`build_strata(ds)`                       分层表（含 flip_bin / 条件数 / 严重度 / 触发因子 / 困难标记）
`hard_positive_mask(ds, tier=...)`       预声明的困难阳性子群掩码
`calib_view(ds)`                         'fit'/'calib' + 'val'/'test' 的合并视图
`split_view(ds, name)`                   取 'fit'|'calib'|'val'|'test' 的行号
`strata_summary(ds)`                     各层的样本量（含 n 门槛判定），给成员挑层用

**重要**：本模块产出的所有分层列（group / severity / flip_bin / trigger_factor /
hard_positive）都是**事后标签**，只能用于分层与评价，禁止进入策略或分类器的输入。
策略/探针唯一允许的信息通道是 `env.observe(state)`。

flip_distance 接口契约（R6 已交付，2026-11-24）
-----------------------------------------------
`exp01_revision/outputs/r6/_detail/flip_distance.csv`（1.9 MB，含 record_id，
已在 `exp01_revision/.gitignore` 排除，**只读、不得复制进 exp02 的入库路径**）
行顺序与 `exp01.data.get_dataset()` 完全一致，因此按位置对齐即可。

语义（**方向别搞混**）
- 阳性：至少**降**多少分才能让 C1∧C2∧C3 全部失效（三条同时不成立），≥1；
- 阴性：至少**加**多少分才能让**任一**条件成立，≥1，99.9% 走 C3 路径；
- 单位是"分"，不是标准化单位；跨条件比较用 `flip_distance_standardization()`
  给出的 train_mean / train_sd 换算（尺度由**训练集**确定）。
- 分档用 `flip_distance`，**不要**用 `min_satisfied_margin` / `dist_to_boundary`：
  阳性中位 13 分但 sd 23.2；压线阳性里 7.2% 仍 >20，非压线阳性里 38.7% >20。

发现顺序（优先级从上到下）
1. 环境变量 `EXP02_FLIP_DISTANCE_CSV`
2. `exp01_revision/outputs/r6/_detail/flip_distance.csv`（位置对齐，校验 record_id）
3. `exp01_revision/outputs/**/flip_distance*.csv`（按 record_id / pattern_hash 连接）
4. 可导入模块 `exp01_revision.flip_distance.compute_flip_distance` 等（重算，约 33 s）

未就绪时全部降级为 NaN，并写进 `flip_distance_status()['reason']`，
依赖此分档的图表必须标注 `flip_distance: unavailable (degraded)`。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# exp01 共享模块（只读复用）。导入即把 p3c 加入 sys.path。
from exp01.data import (  # noqa: F401  (re-export)
    FACTOR_ITEMS,
    MARGIN_COLUMNS,
    MAIN_FACTORS,
    Dataset,
    compute_margins,
    dominant_factor,
    get_dataset,
    get_frame,
    item_factor_map,
    sanity_report,
)

try:  # 附加 7 题（不进任何主因子，只进总分与阳性题数）
    from p3c.config import OTHER_ITEMS  # type: ignore
except Exception:  # pragma: no cover - 兜底常量，与 p3c.config 一致
    OTHER_ITEMS = [19, 44, 59, 60, 64, 66, 89]

SPLIT_SEED = C.SPLIT_SEED


# ==========================================================================
# flip_distance：外部产物读取 + 降级
# ==========================================================================
_FLIP_MODULES = (
    "exp01_revision.flip_distance",
    "exp01rev.flip",
    "exp01rev.flip_distance",
    "exp01_revision.flip",
)
R6_DETAIL_CSV = C.EXP01_REVISION_DIR / "outputs" / "r6" / "_detail" / "flip_distance.csv"
R6_STD_JSON = C.EXP01_REVISION_DIR / "outputs" / "r6" / "r6_standardization.json"


def _flip_from_csv(path: Path, ds: Dataset) -> np.ndarray:
    df = pd.read_csv(path)
    out = np.full(len(ds), np.nan, dtype=float)
    if {"record_id", "flip_distance"} <= set(df.columns):
        rid = df["record_id"].to_numpy()
        vals = df["flip_distance"].to_numpy(dtype=float)
        if rid.size == len(ds) and np.array_equal(rid.astype(np.int64), ds.record_id.astype(np.int64)):
            return vals                                  # 位置对齐，R6 的约定
        pos = {int(r): i for i, r in enumerate(ds.record_id)}
        for r, v in zip(rid, vals):
            j = pos.get(int(r))
            if j is not None:
                out[j] = float(v)
    elif {"pattern_hash", "flip_distance"} <= set(df.columns):
        table = dict(zip(df["pattern_hash"].astype(str), df["flip_distance"].to_numpy(float)))
        out = np.asarray([table.get(h, np.nan) for h in ds.pattern_hash], dtype=float)
    else:
        raise ValueError(
            f"{path} 缺少列：需要 (record_id,flip_distance) 或 (pattern_hash,flip_distance)"
        )
    return out


def _flip_from_r6(ds: Dataset) -> np.ndarray | None:
    """R6 详细表：行序与 get_dataset() 一致，按位置读并校验 record_id。"""
    if not R6_DETAIL_CSV.exists():
        return None
    arr = _flip_from_csv(R6_DETAIL_CSV, ds)
    if np.isfinite(arr).mean() < 0.99:
        raise ValueError(f"{R6_DETAIL_CSV} 与当前 Dataset 行序不匹配（覆盖率不足）")
    return arr


def _flip_from_module(ds: Dataset):
    import importlib

    for name in _FLIP_MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        fn = getattr(mod, "compute_flip_distance", None)
        if fn is None:
            continue
        arr = np.asarray(fn(ds), dtype=float)
        if arr.shape != (len(ds),):
            raise ValueError(f"{name}.compute_flip_distance 返回形状 {arr.shape} != ({len(ds)},)")
        return arr, f"module:{name}"
    return None, None


@lru_cache(maxsize=4)
def _flip_distance_cached(seed: int) -> tuple[np.ndarray, dict]:
    ds = get_dataset(seed)
    tried: list[str] = []

    env_path = os.environ.get("EXP02_FLIP_DISTANCE_CSV")
    if env_path:
        p = Path(env_path)
        tried.append(f"env:{p}")
        if p.exists():
            arr = _flip_from_csv(p, ds)
            return arr, _flip_report(arr, f"env:{p}", tried, dirs=ds)

    tried.append(f"r6:{R6_DETAIL_CSV}")
    try:
        arr = _flip_from_r6(ds)
    except Exception as exc:
        arr = None
        tried.append(f"  skipped: {exc}")
    if arr is not None:
        return arr, _flip_report(arr, f"r6:{R6_DETAIL_CSV}", tried, dirs=ds)

    if C.EXP01_REVISION_DIR.exists():
        for p in sorted(C.EXP01_REVISION_DIR.glob("**/flip_distance*.csv")):
            if p == R6_DETAIL_CSV:
                continue
            tried.append(f"file:{p}")
            try:
                arr = _flip_from_csv(p, ds)
            except Exception as exc:
                tried.append(f"  skipped: {exc}")
                continue
            return arr, _flip_report(arr, f"file:{p}", tried, dirs=ds)
    else:
        tried.append(f"dir-missing:{C.EXP01_REVISION_DIR}")

    arr, source = _flip_from_module(ds)
    if arr is not None:
        return arr, _flip_report(arr, source or "module", tried, dirs=ds)

    return np.full(len(ds), np.nan), {
        "status": C.DEGRADED,
        "source": None,
        "coverage": 0.0,
        "reason": "flip_distance 不可用（R6 产物、CSV 与 compute_flip_distance 均未找到）",
        "tried": tried,
        "contract": "见 exp02.data 模块文档：EXP02_FLIP_DISTANCE_CSV 或 compute_flip_distance(ds.X,...)",
    }


def _flip_report(arr: np.ndarray, source: str, tried: list[str], dirs: Dataset | None = None) -> dict:
    cov = float(np.isfinite(arr).mean()) if arr.size else 0.0
    rep = {
        "status": C.OK if cov >= 0.99 else C.DEGRADED,
        "source": source,
        "coverage": cov,
        "reason": "" if cov >= 0.99 else f"覆盖率仅 {cov:.1%}",
        "tried": list(tried),
    }
    if dirs is not None and cov >= 0.99:
        pos = dirs.y == 1
        rep["positive_median"] = float(np.median(arr[pos])) if pos.any() else float("nan")
        rep["sd"] = float(np.std(arr))
    return rep


def flip_distance_standardization() -> dict:
    """R6 给出的标准化尺度（由训练集确定；只用于跨条件可比，不用于模型）。"""
    if R6_STD_JSON.exists():
        try:
            obj = json.loads(R6_STD_JSON.read_text(encoding="utf-8"))
            return {
                "status": C.OK,
                "train_mean": float(obj["train_mean"]),
                "train_sd": float(obj["train_sd"]),
                "n_train": int(obj.get("n_train", -1)),
                "source": str(R6_STD_JSON),
            }
        except Exception as exc:                     # 文件在但读不动
            return {"status": C.DEGRADED, "reason": str(exc)[:160], "source": str(R6_STD_JSON)}
    ds = get_dataset()
    fd = get_flip_distance(ds)
    ok = np.isfinite(fd) & (ds.split == "train")
    if ok.sum() < 10:
        return {"status": C.DEGRADED, "reason": "既无 r6_standardization.json，也无可用的训练集 flip_distance"}
    return {
        "status": C.DEGRADED,
        "train_mean": float(np.mean(fd[ok])),
        "train_sd": float(np.std(fd[ok])),
        "n_train": int(ok.sum()),
        "reason": "r6_standardization.json 缺失，退化为本脚本内按训练集重算",
    }


def get_flip_distance(ds: Dataset | None = None, seed: int = SPLIT_SEED) -> np.ndarray:
    """(n,) float；不可用时全 NaN（调用方必须按 status 标注，不得静默当 0）。"""
    arr, _ = _flip_distance_cached(seed)
    if ds is not None and len(ds) != arr.size:
        raise ValueError("flip_distance 与 ds 行数不一致")
    return arr


def flip_distance_status(seed: int = SPLIT_SEED) -> dict:
    """flip_distance 可用性报告（写进 outputs/x/ 与各 SUMMARY 的"数据可用性"一节）。"""
    _, rep = _flip_distance_cached(seed)
    return dict(rep)


# ==========================================================================
# 分层构造（事后标签，禁止进入策略/探针输入）
# ==========================================================================
FLIP_BIN_EDGES = (1.0, 5.0, 10.0, 20.0, 40.0)      # 含右端点：<=1 / 2-5 / 6-10 / 11-20 / 21-40 / >40
FLIP_BIN_LABELS = ("<=1", "2-5", "6-10", "11-20", "21-40", ">40", "NA")
COND_LABELS = {0: "none", 1: "single", 2: "double", 3: "triple"}


def _flip_bins(fd: np.ndarray) -> np.ndarray:
    """按 R6 建议分档：<=1 是"降一分就翻"，>40 是"怎么降都还是阳性"。"""
    out = np.full(fd.shape, "NA", dtype=object)
    ok = np.isfinite(fd)
    idx = np.digitize(fd[ok], FLIP_BIN_EDGES, right=True)     # 0..5
    idx = np.clip(idx, 0, len(FLIP_BIN_LABELS) - 2)
    out[ok] = np.asarray(FLIP_BIN_LABELS[:-1], dtype=object)[idx]
    return out


def _severity_quintile(total: np.ndarray) -> np.ndarray:
    """按**全样本**总分分位切 5 档（固定边界，子集切分不会漂移）。"""
    edges = np.quantile(np.asarray(total, dtype=float), [0.2, 0.4, 0.6, 0.8])
    return np.digitize(np.asarray(total, dtype=float), edges, right=False) + 1  # 1..5


def build_strata(ds: Dataset) -> pd.DataFrame:
    """分层表（与 ds 行序对齐）。列含义见模块文档。

    所有列都是**事后派生**标签：只允许用于分层、评价与作图，
    禁止作为策略/分类器输入（规范 2.4）。

    困难子群的两个层级都用 `flip_distance`（R6 精确 MILP）：
    `hard_positive` = y==1 且 group ∈ {G3,G5,G6,G7}；
    `hard_near_boundary` = 前者中 flip_distance ≤ 子群 25% 分位。
    `margin_min_satisfied` / `margin_quantile_pos` 仅作描述性列，**不参与**定义。
    分位阈值与规模写在 `df.attrs`（`hard_fd_threshold` / `hard_positive_n`）。
    """
    n = len(ds)
    fd = get_flip_distance(ds)
    std = flip_distance_standardization()
    fd_z = (
        (fd - std["train_mean"]) / std["train_sd"]
        if std.get("status") == C.OK and std.get("train_sd")
        else np.full(n, np.nan)
    )
    n_cond = (ds.c1.astype(int) + ds.c2.astype(int) + ds.c3.astype(int))
    margin = ds.margins[:, 3]                      # min_satisfied_margin（阳性才有意义）
    pos = ds.y == 1
    q = np.full(n, np.nan)
    if pos.any():
        vals = margin[pos]
        ranks = np.argsort(np.argsort(vals, kind="stable"), kind="stable")
        q[pos] = ranks / max(1, len(vals) - 1)

    dom = dominant_factor(ds)
    trigger = np.where(ds.c3 == 1, dom.astype(object), np.nan)

    # 困难阳性子群的操作化定义（R6 修正：用 flip_distance，不用 margin / dist_to_boundary）
    #   hard_positive      = y==1 且 group ∈ {G3,G5,G6,G7}
    #   hard_near_boundary = hard_positive 中 flip_distance ≤ 该子群 25% 分位者
    hard = pos & np.isin(ds.group_name, C.HARD_POSITIVE_GROUPS)
    fd_thr = np.nan
    if hard.any() and np.isfinite(fd[hard]).any():
        fd_thr = float(np.nanquantile(fd[hard], C.HARD_BOUNDARY_QUANTILE))
        near = hard & np.isfinite(fd) & (fd <= fd_thr)
    else:                                   # flip_distance 降级时该层为空，不静默当 0
        near = np.zeros(n, dtype=bool)

    df = pd.DataFrame(
        {
            "split": ds.split,
            "group": ds.group_name,
            "y": ds.y.astype(int),
            "total": ds.total,
            "pst": ds.pst,
            "max_factor_mean": ds.max_factor_mean,
            "n_conditions": n_cond,
            "condition_share": np.asarray(
                [COND_LABELS[int(k)] for k in n_cond], dtype=object
            ),
            "single_vs_multi": np.where(n_cond == 1, "single", "multi").astype(object),
            "severity_quintile": _severity_quintile(ds.total),
            "flip_distance": fd,
            "flip_distance_z": fd_z,
            "flip_bin": _flip_bins(fd),
            "margin_min_satisfied": margin,
            "margin_quantile_pos": q,
            "trigger_factor": trigger,
            "hard_positive": hard,
            "hard_near_boundary": near,
            "pattern_size": ds.pattern_size,
        }
    )
    df["stratum_key"] = (
        df["group"].astype(str)
        + "|c" + df["n_conditions"].astype(str)
        + "|sev" + df["severity_quintile"].astype(str)
        + "|flip" + df["flip_bin"].astype(str)
    )
    df.attrs["hard_positive_n"] = int(hard.sum())
    df.attrs["hard_fd_threshold"] = fd_thr
    df.attrs["hard_fd_quantile"] = C.HARD_BOUNDARY_QUANTILE
    df.attrs["flip_distance_status"] = flip_distance_status(SPLIT_SEED)["status"]
    return df


def hard_positive_mask(ds: Dataset, tier: str = "primary", strata: pd.DataFrame | None = None) -> np.ndarray:
    """预声明的困难阳性子群（规范 0.6 的 `hard_positive`）。

    操作化定义（**两个层级都用 flip_distance，不用 min_satisfied_margin / dist_to_boundary**）
    - tier="primary"       : `y==1 且 group ∈ {G3,G5,G6,G7}`（R6 前即可算，不依赖 flip_distance）
    - tier="near_boundary" : primary 中 `flip_distance ≤ 该子群 25% 分位`（分位阈值见
      `build_strata(ds).attrs["hard_fd_threshold"]`）。flip_distance 降级时该层为空。

    `margin_quantile_pos` 只作描述性列保留，**不参与**困难子群定义。
    """
    if tier == "primary":
        return (ds.y == 1) & np.isin(ds.group_name, C.HARD_POSITIVE_GROUPS)
    if tier == "near_boundary":
        df = build_strata(ds) if strata is None else strata
        return df["hard_near_boundary"].to_numpy(dtype=bool)
    raise ValueError(f"unknown hard_positive tier: {tier}")


def strata_summary(ds: Dataset, strata: pd.DataFrame | None = None) -> pd.DataFrame:
    """各层的样本量 + 预声明门槛判定（n≥300 推断 / 80–300 探索 / <80 只报计数）。"""
    df = build_strata(ds) if strata is None else strata
    keys = ["group", "n_conditions", "flip_bin", "severity_quintile"]
    rows = []
    for kvals, part in df.groupby(keys, dropna=False):
        n = len(part)
        npos = int(part["y"].sum())
        rows.append(
            {
                **dict(zip(keys, kvals if isinstance(kvals, tuple) else (kvals,))),
                "N": n,
                "positives": npos,
                "hard_positive": int(part["hard_positive"].sum()),
                "positive_rate": npos / n if n else np.nan,
                "gate": (
                    "infer" if n >= C.MIN_N_INFER
                    else "explore" if n >= C.MIN_N_EXPLORE
                    else "count_only"
                ),
            }
        )
    out = pd.DataFrame(rows).sort_values(["group", "N"], ascending=[True, False])
    return out.reset_index(drop=True)


# ==========================================================================
# 开发/评价分离：train 内部再切 fit / calib（按 pattern_hash 分组）
# ==========================================================================
def _two_way_group_split(hashes: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """把 hashes 按**整组**切成长短两段，返回 'fit'/'calib'（组不跨分区）。"""
    hashes = np.asarray(hashes)
    uniq, inv = np.unique(hashes, return_inverse=True)
    size = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))                   # 先打散，避免同尺寸组的固定顺序
    order = order[np.argsort(-size[order], kind="stable")]   # 大组先放，逼近目标比例
    target = np.asarray([(1.0 - frac) * size.sum(), frac * size.sum()])
    filled = np.zeros(2)
    assign = np.zeros(len(uniq), dtype=np.int8)
    for gid in order:
        j = int(np.argmax(target - filled))
        assign[gid] = j
        filled[j] += size[gid]
    names = np.asarray(["fit", "calib"], dtype=object)
    return names[assign[inv]]


@lru_cache(maxsize=4)
def _calib_view_cached(seed: int, frac: float, calib_seed: int) -> np.ndarray:
    ds = get_dataset(seed)
    view = np.asarray(ds.split, dtype=object).copy()
    tr = np.where(ds.split == "train")[0]
    sub = _two_way_group_split(ds.pattern_hash[tr], frac, calib_seed)
    view[tr] = sub
    return view


def calib_view(ds: Dataset | None = None, seed: int = SPLIT_SEED) -> np.ndarray:
    """返回逐行分区标签：'fit' / 'calib' / 'val' / 'test'。

    'fit' 与 'calib' 是 **train 内部**按 pattern_hash 整组切分的结果
    （`config.CALIB_FRACTION_OF_TRAIN`，种子 `config.CALIB_SEED`），
    保证两者不共享同一作答模式。
    """
    return _calib_view_cached(seed, C.CALIB_FRACTION_OF_TRAIN, C.CALIB_SEED)


def split_view(ds: Dataset, name: str, seed: int = SPLIT_SEED) -> np.ndarray:
    """取 'fit'|'calib'|'val'|'test' 的行号（train 会自动展开成 fit+calib）。"""
    if name == "train":
        return np.where(ds.split == "train")[0]
    return np.where(calib_view(ds, seed) == name)[0]


def view_counts(ds: Dataset, seed: int = SPLIT_SEED) -> dict[str, int]:
    v = calib_view(ds, seed)
    out = {k: int((v == k).sum()) for k in ("fit", "calib", "val", "test")}
    out["train"] = out["fit"] + out["calib"]
    return out


def availability_report(seed: int = SPLIT_SEED) -> dict:
    """数据可用性总览（sanity / 各 SUMMARY 的"数据可用性"一节直接引用）。"""
    ds = get_dataset(seed)
    rep = sanity_report(seed)
    rep["views"] = view_counts(ds, seed)
    rep["flip_distance"] = flip_distance_status(seed)
    rep["flip_distance_std"] = flip_distance_standardization()
    rep["strata"] = {
        "flip_bins": list(FLIP_BIN_LABELS),
        "hard_positive_groups": list(C.HARD_POSITIVE_GROUPS),
        "hard_boundary_quantile": C.HARD_BOUNDARY_QUANTILE,
        "note": "分档用 flip_distance（R6 精确 MILP），不用 dist_to_boundary",
    }
    return rep
