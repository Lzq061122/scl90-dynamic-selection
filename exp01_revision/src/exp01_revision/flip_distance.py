"""总体判定翻转距离（exact flip distance）——EXP-01-R6。

问题
----
EXP-01 用 `min_satisfied_margin`（已满足条件中的最小标准化裕度）表示"阳性有多稳"。
但 R0 是 **OR**：`Y = C1 ∨ C2 ∨ C3`。一个样本只要某项勉强过线、其他条件大幅超标，
仍然是稳健阳性。因此"最小已满足裕度"不能表示"距离整体翻转边界有多远"。

定义
----
- **阳性记录**：至少需要**降低多少个作答计分点**，才能使该答卷的**全部**阳性条件同时失效。
      最小化  Σ(x_i − x'_i)
      s.t.    0 ≤ x'_i ≤ x_i，整数
              Σ x'_i ≤ total_thr − 1
              #{i : x'_i > 0} ≤ pst_thr
              ∀ f:    Σ_{i∈f} x'_i ≤ n_f − 1
  等价于最大化保留分数 Σ x'_i。用 `scipy.optimize.milp` 精确求解。

- **阴性记录**：至少需要**增加多少分**才能使任一条件成立。三条路径取最小：
      d_C1 = max(0, total_thr − total)
      d_C2 = max(0, pst_thr + 1 − pst)
      d_C3 = min_f max(0, n_f − Σ_f)
  阴性时三条路径都 ≥ 1（否则已是阳性）。闭式解，无需优化。

不可行性：清零全部题目总能得到阴性，故阳性问题恒可行；阴性三条路径的加分量
不超过各题剩余容量（4 − x_i），需断言验证。

用法
----
    from exp01_revision.flip_distance import compute_flip_distance
    fd, info = compute_flip_distance(X, total, pst, c1, c2, c3, factor_index)
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

TOTAL_THR = 70          # C1: total >= 70
PST_THR = 43            # C2: pst > 43（严格大于）
FACTOR_THR = 1.0        # C3: max factor mean >= 1


# --------------------------------------------------------------------------
# 阳性：MILP
# --------------------------------------------------------------------------
def flip_distance_positive(
    x: np.ndarray,
    factor_index: list[np.ndarray],
    total_thr: int = TOTAL_THR,
    pst_thr: int = PST_THR,
    time_limit: float | None = 30.0,
) -> tuple[int, bool, float]:
    """单条阳性答卷的最小降分翻转量。

    Parameters
    ----------
    x : (90,) int，0..4
    factor_index : 每个因子包含的题号下标列表（共 9 个，可能不覆盖全部 90 题）

    Returns
    -------
    (flip_distance, is_optimal, obj_kept, x_prime)
        flip_distance = total - 保留分数；is_optimal=False 表示 MILP 未证最优。
        x_prime 为最优解下每条题目的保留分数（用于独立的可行性复算验证）。
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    total = float(x.sum())

    nz_idx = np.where(x > 0)[0]
    # 快路径：若把非零题清零的题数不超过 pst_thr 且清零后 total 已达标，可先算一个候选
    # （不做剪枝，避免与 MILP 结果不一致；仅在变量数很小时直接走 MILP）

    nz = nz_idx.size
    # 变量：[x'(n), z(n)]
    c = np.zeros(2 * n)
    c[:n] = -1.0                       # maximize sum(x') == minimize -sum(x')

    lb = np.zeros(2 * n)
    ub = np.concatenate([x.copy(), np.ones(n)])
    integrality = np.ones(2 * n)

    rows = []
    lo = []
    hi = []

    # (1) x'_i - x_i * z_i <= 0
    for i in nz_idx:
        r = np.zeros(2 * n)
        r[i] = 1.0
        r[n + i] = -x[i]
        rows.append(r)
        lo.append(-np.inf)
        hi.append(0.0)

    # (2) sum(z) <= pst_thr
    r = np.zeros(2 * n)
    r[n:] = 1.0
    rows.append(r)
    lo.append(-np.inf)
    hi.append(float(pst_thr))

    # (3) sum(x') <= total_thr - 1
    r = np.zeros(2 * n)
    r[:n] = 1.0
    rows.append(r)
    lo.append(-np.inf)
    hi.append(float(total_thr - 1))

    # (4) 每个因子 sum_f(x') <= n_f - 1
    for items in factor_index:
        items = np.asarray(items, dtype=int)
        if items.size == 0:
            continue
        r = np.zeros(2 * n)
        r[items] = 1.0
        rows.append(r)
        lo.append(-np.inf)
        hi.append(float(items.size - 1))

    A = csr_matrix(vstack([csr_matrix(r.reshape(1, -1)) for r in rows]))
    constraints = LinearConstraint(A, np.asarray(lo), np.asarray(hi))

    res = milp(
        c=c,
        constraints=constraints,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        options={"time_limit": time_limit, "presolve": True} if time_limit else {"presolve": True},
    )

    if res.x is None:
        # 理论上不可行不会发生（清零恒可行）；保守回退：全清零
        return int(total), False, 0.0, np.zeros(n)

    xp = np.round(res.x[:n]).astype(float)
    kept = float(xp.sum())
    ok = bool(res.status == 0)          # 0 = optimal
    return int(round(total - kept)), ok, kept, xp


# --------------------------------------------------------------------------
# 阴性：闭式
# --------------------------------------------------------------------------
def flip_distance_negative(
    x: np.ndarray,
    factor_index: list[np.ndarray],
    total_thr: int = TOTAL_THR,
    pst_thr: int = PST_THR,
) -> tuple[int, str, bool]:
    """单条阴性答卷的最小加分翻转量，返回 (d, 触发的路径, 容量是否足够)。"""
    x = np.asarray(x, dtype=float)
    total = float(x.sum())
    nz = int((x > 0).sum())

    d_c1 = max(0.0, total_thr - total)
    d_c2 = max(0.0, (pst_thr + 1) - nz)
    d_c3 = np.inf
    for items in factor_index:
        items = np.asarray(items, dtype=int)
        if items.size == 0:
            continue
        s = float(x[items].sum())
        d_c3 = min(d_c3, max(0.0, items.size - s))

    cands = {"C1": d_c1, "C2": d_c2, "C3": float(d_c3)}
    path = min(cands, key=lambda k: cands[k])
    d = cands[path]

    # 容量检查：加分不能超过 4 - x_i
    room = float((4.0 - x).sum())
    room_f = {}
    for j, items in enumerate(factor_index):
        items = np.asarray(items, dtype=int)
        room_f[j] = float((4.0 - x[items]).sum()) if items.size else 0.0
    if path == "C1":
        feas = room >= d
    elif path == "C2":
        feas = (x.size - nz) >= max(0.0, (pst_thr + 1) - nz)   # 非零题数可增加
    else:
        j = int(np.argmin([max(0.0, np.asarray(it, int).size - float(x[np.asarray(it, int)].sum()))
                           if np.asarray(it, int).size else np.inf for it in factor_index]))
        feas = room_f[j] >= d

    return int(round(d)), path, bool(feas)


# --------------------------------------------------------------------------
# 批量
# --------------------------------------------------------------------------
def compute_flip_distance(
    X: np.ndarray,
    total: np.ndarray,
    pst: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    factor_index: list[np.ndarray],
    verbose: bool = False,
) -> dict:
    """批量计算。返回 dict：
        flip_distance (n,) int
        fd_path       (n,) object  —— 阳性为 'ALL'（三条同时失效），阴性为触发路径
        fd_optimal    (n,) bool
        fd_feasible   (n,) bool
    """
    X = np.asarray(X)
    n = X.shape[0]
    fd = np.zeros(n, dtype=np.int64)
    path = np.empty(n, dtype=object)
    optimal = np.ones(n, dtype=bool)
    feasible = np.ones(n, dtype=bool)
    verified = np.ones(n, dtype=bool)

    pos = (c1 | c2 | c3)
    n_opt_fail = 0
    n_infeas = 0
    n_unverified = 0

    for i in range(n):
        xi = X[i]
        if pos[i]:
            d, ok, _kept, xp = flip_distance_positive(xi, factor_index)
            fd[i] = d
            path[i] = "ALL"
            if not ok:
                optimal[i] = False
                n_opt_fail += 1
            # 独立可行性复算：最优 x' 必须让三条条件同时失效，且降分恰等于 flip_distance
            t2 = float(xp.sum())
            p2 = int((xp > 0).sum())
            mf2 = max(
                float(xp[np.asarray(it, int)].mean()) if np.asarray(it, int).size else 0.0
                for it in factor_index
            )
            good = (
                (t2 < TOTAL_THR) and (p2 <= PST_THR) and (mf2 < FACTOR_THR)
                and abs((float(xi.sum()) - t2) - d) < 1e-9
                and 1 <= d <= int(xi.sum())
            )
            if not good:
                verified[i] = False
                n_unverified += 1
        else:
            d, pth, feas = flip_distance_negative(xi, factor_index)
            fd[i] = d
            path[i] = pth
            if not feas:
                feasible[i] = False
                n_infeas += 1
            if d < 1:
                verified[i] = False
                n_unverified += 1
        if verbose and (i + 1) % 2000 == 0:
            print(f"  ... {i + 1}/{n}", flush=True)

    if n_opt_fail:
        print(f"[warn] {n_opt_fail} 条阳性 MILP 未证最优（time_limit 触发）")
    if n_infeas:
        print(f"[warn] {n_infeas} 条阴性加分量超出剩余容量（应为 0）")
    if n_unverified:
        print(f"[warn] {n_unverified} 条未通过独立可行性复算（应为 0）")
    else:
        print(f"[ok]   {n} 条全部通过独立可行性复算")

    return {
        "flip_distance": fd,
        "fd_path": path,
        "fd_optimal": optimal,
        "fd_feasible": feasible,
        "fd_verified": verified,
    }


# --------------------------------------------------------------------------
# 验证：可行性 + 与启发式的对比
# --------------------------------------------------------------------------
def verify_one(x: np.ndarray, factor_index: list[np.ndarray], fd: int, verbose: bool = False) -> dict:
    """对一条阳性记录，按 MILP 最优解构造 X' 并复算标签，必须变为阴性。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    total = float(x.sum())

    c = np.zeros(2 * n)
    c[:n] = -1.0
    lb, ub = np.zeros(2 * n), np.concatenate([x.copy(), np.ones(n)])
    integrality = np.ones(2 * n)
    rows, lo, hi = [], [], []
    for i in np.where(x > 0)[0]:
        r = np.zeros(2 * n); r[i] = 1.0; r[n + i] = -x[i]
        rows.append(r); lo.append(-np.inf); hi.append(0.0)
    r = np.zeros(2 * n); r[n:] = 1.0
    rows.append(r); lo.append(-np.inf); hi.append(float(PST_THR))
    r = np.zeros(2 * n); r[:n] = 1.0
    rows.append(r); lo.append(-np.inf); hi.append(float(TOTAL_THR - 1))
    for items in factor_index:
        items = np.asarray(items, int)
        if not items.size:
            continue
        r = np.zeros(2 * n); r[items] = 1.0
        rows.append(r); lo.append(-np.inf); hi.append(float(items.size - 1))
    A = csr_matrix(vstack([csr_matrix(r.reshape(1, -1)) for r in rows]))
    res = milp(c=c, constraints=LinearConstraint(A, np.asarray(lo), np.asarray(hi)),
               integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": 30.0, "presolve": True})
    xp = np.round(res.x[:n]).astype(int)

    t2 = float(xp.sum())
    p2 = int((xp > 0).sum())
    mf2 = max(float(xp[np.asarray(it, int)].mean()) if np.asarray(it, int).size else 0.0
              for it in factor_index)
    ok_rule = (t2 < TOTAL_THR) and (p2 <= PST_THR) and (mf2 < FACTOR_THR)
    reduced = total - t2
    return {
        "flip_distance": int(round(reduced)),
        "reported": fd,
        "match": int(round(reduced)) == fd,
        "flipped_to_negative": bool(ok_rule),
        "x_prime_total": t2,
        "x_prime_pst": p2,
        "x_prime_maxfac": mf2,
    }
