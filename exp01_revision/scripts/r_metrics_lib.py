"""R2/R3 共用工具：正确的 logistic 校准、ECE / Reliability、聚类 bootstrap、基线规则。

本文件是 **EXP-01-R 修正** 的共用库，只被 `r2_multiclass.py` / `r3_calibration.py` 使用。
它 **不改动** `exp01_intrinsic/src/exp01_probe.py` 与 `scripts/e_probe.py`（原版产物必须保留对照）。

与原版的三处差异（详见 outputs/r2/deviations.md、outputs/r3/deviations.md）
---------------------------------------------------------------------------
1. `metric_vector` 的最后一列（原版用 `np.linalg.lstsq` 拟合 `y ~ logit(p)` 取斜率）
   本库改为 `calib_ab()`：`logit P(Y=1) = alpha + beta * logit(p_pred)` 的 2 参数
   logistic 极大似然解（Newton-IRLS）。前者是"y 对 logit(p) 的线性回归斜率"，
   后者才是标准 Calibration Slope，两者不是同一统计量。
2. 聚类 bootstrap 改为 **逐分量 nan 容忍**（`cluster_boot`）：原版 `pr.multi_boot` 在
   任一分量为 nan 时丢弃整轮重抽样，会让稀有类（G2/G6）的缺失连累其它分量的 CI。
3. 校准器一律在 **训练集内部** 拟合（`nested_split` / `calib_partition`），
   评价分区（val）只读不拟合。

只读约定
--------
- `analysis_ready.csv` 只读，SHA256 由 `exp01.data.get_dataset` 启动即校验。
- 本库不写任何文件；写盘由调用脚本决定（只允许写 exp01_revision/outputs/r2|r3）。
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REV_ROOT = Path(__file__).resolve().parents[1]           # exp01_revision/
REPO_ROOT = REV_ROOT.parent                              # scl90-dynamic-selection/
EXP01_SRC = REPO_ROOT / "exp01_intrinsic" / "src"
if str(EXP01_SRC) not in sys.path:
    sys.path.insert(0, str(EXP01_SRC))

import exp01_probe as pr                                  # noqa: E402
from exp01 import config, data, viz                       # noqa: E402

SEED = config.BOOTSTRAP_SEED          # 20261124，与原版一致
N_BOOT_MAIN = 1000
N_BOOT_AUX = 500
ALPHA = 0.05

POS_GROUPS = ("G2", "G3", "G5", "G6", "G7")


# ==========================================================================
# 0. 复现表头
# ==========================================================================
def header(title: str, extra: dict | None = None) -> str:
    """打印版本与参数（规范要求：可从干净进程重跑，打印版本与参数）。"""
    import matplotlib
    import scipy
    import sklearn

    font = viz.setup_style()
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(f"python      : {sys.version.split()[0]} ({platform.platform()})")
    print(f"numpy/pandas: {np.__version__} / {pd.__version__}")
    print(f"sklearn/scipy/matplotlib: {sklearn.__version__} / "
          f"{scipy.__version__} / {matplotlib.__version__}")
    print(f"font        : {font}")
    print(f"data        : {config.ANALYSIS_READY}")
    print(f"sha256(期望): {config.ANALYSIS_READY_SHA256}")
    print(f"seed        : {SEED}  alpha={ALPHA}  "
          f"boot(main/aux)={N_BOOT_MAIN}/{N_BOOT_AUX}")
    if extra:
        for k, v in extra.items():
            print(f"{k:<12}: {v}")
    print("-" * 78)
    return font


def savefig(fig, out_dir: Path, name: str) -> Path:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path}")
    return path


# ==========================================================================
# 1. 基础指标
# ==========================================================================
def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def logloss(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    return pr.auc_fast(np.asarray(p, float), np.asarray(y, float))


# ==========================================================================
# 2. 标准 Logistic 校准（核心修正）
# ==========================================================================
def calib_ab(p: np.ndarray, y: np.ndarray, max_iter: int = 200,
             tol: float = 1e-10, ridge: float = 1e-8) -> tuple[float, float, bool]:
    """拟合 `logit P(Y=1) = alpha + beta * logit(p)`，返回 (alpha, beta, converged)。

    - 2 参数 logistic 极大似然（Newton-IRLS），**不是** OLS `y ~ logit(p)`。
    - `ridge` 只加在斜率分量上（1e-8），仅在准完全分离时提供数值稳定；对正常数据的影响 < 1e-4。
    - 理想值：alpha = 0（无系统性偏移）、beta = 1（无过度自信/不足自信）。
      beta < 1 = 过度自信（预测过极端），beta > 1 = 保守（预测过平）。
    """
    y = np.asarray(y, float)
    if y.size < 5 or y.min() == y.max():
        return float("nan"), float("nan"), False
    x = logit(p)
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2, dtype=float)
    R = np.diag([0.0, ridge])
    converged = False
    for _ in range(max_iter):
        eta = X @ b
        eta = np.clip(eta, -35.0, 35.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-10, None)
        g = X.T @ (mu - y) + R @ b
        H = (X * w[:, None]).T @ X + R
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan"), False
        b -= step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    return float(b[0]), float(b[1]), converged


def calib_apply(p: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """把 (alpha, beta) 应用到概率上：sigmoid(alpha + beta*logit(p))。"""
    return 1.0 / (1.0 + np.exp(-(alpha + beta * logit(p))))


def platt_fit(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt Scaling（1-D logistic，对 logit(p) 做线性重标定）。"""
    a, b, _ = calib_ab(p, y)
    return a, b


def isotonic_fit(p: np.ndarray, y: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(p, float), np.asarray(y, float))
    return iso


def legacy_ols_slope(p: np.ndarray, y: np.ndarray) -> float:
    """原版 `exp01_probe.metric_vector` 的最后一列：OLS `y ~ logit(p)` 的斜率。

    保留它 **只为对照**：它衡量的是"y 的条件均值随 logit(p) 变化的线性斜率"，
    不是校准斜率。原报告把它当成 Calibration Slope（理想 1）来解释，是口径错误。
    """
    lp = logit(p)
    A = np.column_stack([np.ones_like(lp), lp])
    try:
        coef, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
        return float(coef[1])
    except Exception:
        return float("nan")


def metric_vector_v2(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """修正版 `metric_vector`：[auc, balanced_acc, brier, logloss, alpha, beta, ece]。

    与 `exp01_probe.metric_vector` 的差异：把 `calib_slope`（OLS 斜率）替换为
    (alpha, beta) 两个标准校准量，并附 ECE。原版函数未改动，可直接对照。
    """
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    a, b, _ = calib_ab(p, y)
    pred = (p >= 0.5).astype(float)
    pos, neg = y == 1, y == 0
    tpr = pred[pos].mean() if pos.any() else np.nan
    tnr = 1.0 - pred[neg].mean() if neg.any() else np.nan
    ece, _ = ece_summary(p, y, n_bins=10, scheme="quantile")
    return np.array([auc(p, y), float(np.nanmean([tpr, tnr])), brier(p, y),
                     logloss(p, y), a, b, ece], dtype=float)


# ==========================================================================
# 3. Reliability / ECE
# ==========================================================================
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0))
    return float((c - h) / d), float((c + h) / d)


def _bin_index(p: np.ndarray, n_bins: int, scheme: str) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, float)
    if scheme == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(p, qs))
        if edges.size < 3:
            edges = np.array([0.0, 0.5, 1.0])
    elif scheme == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(scheme)
    # 保证覆盖右端点
    idx = np.searchsorted(edges, p, side="right") - 1
    idx = np.clip(idx, 0, edges.size - 2)
    return idx, edges


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10,
                      scheme: str = "quantile") -> pd.DataFrame:
    """Reliability Diagram 的数据表（逐箱 n / 平均预测 / 观测率 / Wilson 95%CI）。"""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    idx, edges = _bin_index(p, n_bins, scheme)
    rows = []
    for b in range(edges.size - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        k = int(y[m].sum())
        lo, hi = wilson(k, n)
        rows.append({
            "bin": b,
            "bin_lo": float(edges[b]),
            "bin_hi": float(edges[b + 1]),
            "n": n,
            "mean_pred": float(p[m].mean()),
            "obs_rate": k / n,
            "obs_lo": lo,
            "obs_hi": hi,
            "abs_gap": abs(k / n - float(p[m].mean())),
            "n_pos": k,
        })
    return pd.DataFrame(rows)


def ece_summary(p: np.ndarray, y: np.ndarray, n_bins: int = 10,
                scheme: str = "quantile") -> tuple[float, float]:
    """返回 (ECE, MCE)：ECE = Σ (n_b/N)·|obs - pred|；MCE = max |obs - pred|。"""
    t = reliability_table(p, y, n_bins=n_bins, scheme=scheme)
    if t.empty:
        return float("nan"), float("nan")
    w = t["n"].to_numpy(float)
    gap = t["abs_gap"].to_numpy(float)
    ece = float((w * gap).sum() / max(w.sum(), 1.0))
    mce = float(np.nanmax(gap))
    return ece, mce


# ==========================================================================
# 4. 聚类 bootstrap（pattern_hash）
# ==========================================================================
def cluster_boot(f, clusters, n_boot: int = N_BOOT_MAIN, seed: int = SEED,
                 alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按 `pattern_hash` 聚类重抽样。

    返回 (point, lo, hi, n_valid)：
    - point = f(全部行下标)
    - lo/hi = 逐分量的百分位区间（**逐分量 nan 容忍**，稀有类缺失不会连累其它分量）
    - n_valid = 每个分量有效（非 nan）的重抽样次数
    """
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == c)[0] for c in range(uniq.size)]
    full = np.arange(clusters.size)
    point = np.atleast_1d(np.asarray(f(full), dtype=float))
    k = point.size
    samples = np.full((n_boot, k), np.nan, dtype=float)
    rng = np.random.default_rng(seed)
    n_cl = uniq.size
    for b in range(n_boot):
        pick = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([members[c] for c in pick])
        try:
            samples[b] = np.atleast_1d(np.asarray(f(idx), dtype=float))
        except Exception:
            pass
    lo = np.full(k, np.nan)
    hi = np.full(k, np.nan)
    n_valid = np.zeros(k, dtype=int)
    for j in range(k):
        s = samples[np.isfinite(samples[:, j]), j]
        n_valid[j] = s.size
        if s.size >= 20:
            lo[j] = np.percentile(s, 100 * alpha / 2)
            hi[j] = np.percentile(s, 100 * (1 - alpha / 2))
    return point, lo, hi, n_valid


# ==========================================================================
# 5. 训练集内部的校准分区（校准器绝不接触 val）
# ==========================================================================
def group_kfold(keys: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """按 `pattern_hash` 分组的 K 折（同一 pattern 只落一个折）。"""
    keys = np.asarray(keys)
    uniq = np.unique(keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    fold_of = {u: i % n_folds for i, u in enumerate(perm)}
    return np.asarray([fold_of[k] for k in keys], dtype=int)


def nested_split(keys: np.ndarray, frac_calib: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """把训练集按 `pattern_hash` 分成 (fit, calib) 两个互斥部分。

    校准器只用 `calib`（对 probe 而言是样本外），评价分区 val 完全不参与拟合。
    """
    keys = np.asarray(keys)
    uniq = np.unique(keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_cal = max(1, int(round(frac_calib * uniq.size)))
    calib_keys = set(perm[:n_cal].tolist())
    calib = np.array([k in calib_keys for k in keys])
    return np.where(~calib)[0], np.where(calib)[0]


# ==========================================================================
# 6. 判别基线（阳性内部）
# ==========================================================================
def bin_edges(train_s: np.ndarray, n_bins: int) -> np.ndarray:
    e = np.unique(np.quantile(np.asarray(train_s, float),
                              np.linspace(0, 1, n_bins + 1)))
    if e.size < 2:
        e = np.array([-np.inf, np.inf])
    e[0], e[-1] = -np.inf, np.inf
    return e


def bin_idx(s: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, np.asarray(s, float), side="right") - 1,
                   0, edges.size - 2)


def bin_rule(g_tr_pos: np.ndarray, b_tr_pos: np.ndarray, b_va: np.ndarray,
             n_bins: int, min_cell: int, fallback: str) -> np.ndarray:
    """train-only 的"分层众数规则"：每层取 train 阳性内最频繁的模式。

    `min_cell`：层内 train 阳性少于该值时退回全局众数（避免用 1-2 条记录定规则）。
    返回与 `b_va` 同长的预测标签数组。
    """
    rule: dict[int, str] = {}
    for b in range(n_bins):
        m = b_tr_pos == b
        cnt = np.array([int((g_tr_pos[m] == g).sum()) for g in POS_GROUPS], float)
        if cnt.sum() < min_cell:
            rule[b] = fallback
        else:
            rule[b] = POS_GROUPS[int(np.argmax(cnt))]
    return np.asarray([rule.get(int(b), fallback) for b in b_va], dtype=object)


def modal_group(g_pos: np.ndarray) -> str:
    cnt = pd.Series(g_pos).value_counts()
    return str(cnt.idxmax())


# ==========================================================================
# 7. 分类指标（阳性内部，5 类空间）
# ==========================================================================
def per_class_metrics(true_lab: np.ndarray, pred_lab: np.ndarray,
                      labels: tuple[str, ...]) -> pd.DataFrame:
    """在给定类别空间上计算 per-class 召回/精确/F1（分母只含该类别空间内的样本）。"""
    tl = np.asarray(true_lab)
    pl = np.asarray(pred_lab)
    rows = []
    n = tl.size
    for g in labels:
        tp = int(((tl == g) & (pl == g)).sum())
        fn = int(((tl == g) & (pl != g)).sum())
        fp = int(((tl != g) & (pl == g)).sum())
        sup = tp + fn
        npred = tp + fp
        if sup == 0:                       # 该类在本子集里不存在 → 指标未定义
            rec = prec = f1 = np.nan
        else:
            rec = tp / sup
            prec = tp / npred if npred else 0.0   # sklearn zero_division=0 语义
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"label": g, "support": sup, "n_pred": npred,
                     "recall": rec, "precision": prec, "f1": f1, "n_space": n})
    return pd.DataFrame(rows)


def macro_over(df: pd.DataFrame, col: str, labels=None) -> float:
    sub = df if labels is None else df[df["label"].isin(labels)]
    v = sub[col].to_numpy(float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")
