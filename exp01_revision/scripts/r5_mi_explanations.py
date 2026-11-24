"""R5 附带交付：组内 MI < 全局 MI 的替代解释（逐条量化，不直接断言）。

原报告表述（`outputs/d/SUMMARY.md` §2）：
    「全局 MI 主要测量'是否阳性'，不是'同群体内症状共变'……其余多为分组混合造成的伪关联」
`EXP-01_汇报.md`：「题目之间的关联主要来自'严重度'这个共同因子，不是题目内容本身的真实互补。」

这些是**断言**，而 R5 第 8 条要求列出替代解释并逐一排除/量化。本脚本对下列机制
各自构造可测的推论，给出实测值与判定（判定一律用"支持/不支持 + 条件"的写法）：

  E1 子样本量下降 → MI 估计偏倚
     注意方向：插件式互信息的有限样本偏倚是**上偏**（≈(5−1)(5−1)/(2n) nats）。
     所以"样本量下降"只会把 MI 估高，不能制造下偏。用等大小随机子样本实测该方向。
  E2 范围限制（range restriction）：组内有效取值区间变窄 → MI 的结构性损失
     用「每题熵比 H_group/H_all」「占用的 5×5 格比例」「近常数题比例」量化。
  E3 条件化偏倚（collider）：分组变量本身是题目取值的函数
     关键对照是**同大小但标签无关的伪分组**：两者样本量相同、偏倚相同，
     因此「真实组 − 伪组」才是"按题目派生变量分层"的净效应。
  E4 离散化损失（5 档 vs 2 档）
     不是看绝对值（离散化对两种条件同等作用），而是看「组内/全局」比值是否变。
  E5 "共同严重度因子"的可检验推论
     (a) 组内再按 total 十分位分层（控制严重度）后 MI 是否归零；
     (b) 组内打乱一列的置换零分布：组内 MI 是否仍高于"同边际、独立"。

运行：
    cd exp01_revision/scripts
    $env:PYTHONIOENCODING="utf-8"
    python r5_mi_explanations.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import r5_common as R
from r5_common import log

OUT = R.OUT_R5
GROUPS = ("G0", "G3", "G5", "G6", "G7")
N_VALUES = 5
SRC = R.EXP01 / "outputs" / "d" / "d_pair_synergy.csv"


# --------------------------------------------------------------------------
# MI 原语（5×5，nats；与 d_common.pair_mi / exp01.stats.mutual_info_discrete 同口径）
# --------------------------------------------------------------------------
def mi_codes(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> float:
    code = a.astype(np.int64) * nb + b.astype(np.int64)
    P = np.bincount(code, minlength=na * nb).astype(float).reshape(na, nb)
    P /= P.sum()
    pa = P.sum(axis=1, keepdims=True)
    pb = P.sum(axis=0, keepdims=True)
    Q = pa * pb
    nz = P > 0
    return float(np.sum(P[nz] * np.log(P[nz] / Q[nz])))


def pair_mi(X: np.ndarray, j: int, k: int) -> float:
    return R.C.pair_mi(X, j, k)


def mi_vec(X: np.ndarray, pairs) -> np.ndarray:
    return np.array([pair_mi(X, j, k) for j, k in pairs])


def entropy(x: np.ndarray, k: int = N_VALUES) -> float:
    p = np.bincount(x.astype(np.int64), minlength=k).astype(float)
    p /= p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def occupied_ratio(X: np.ndarray, pairs) -> float:
    """平均占用的 5×5 格比例（25 格中非空格数 / 25）。"""
    v = []
    for j, k in pairs:
        code = X[:, j].astype(np.int64) * N_VALUES + X[:, k].astype(np.int64)
        v.append(np.count_nonzero(np.bincount(code, minlength=25)) / 25.0)
    return float(np.mean(v))


def near_constant_share(X: np.ndarray, thr: float = 0.9) -> float:
    """每题的最大单值占比 > thr 视为"近常数"；返回近常数题比例。"""
    out = []
    for j in range(X.shape[1]):
        p = np.bincount(X[:, j].astype(np.int64), minlength=N_VALUES) / len(X)
        out.append(p.max() > thr)
    return float(np.mean(out))


# --------------------------------------------------------------------------
def main() -> int:
    R.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = R.get_ds()
    X, grp, total = ds.X, ds.group_name, ds.total
    n_all = len(X)
    pairs_all = [(j, k) for j in range(90) for k in range(j + 1, 90)]
    tr = ds.idx(split="train")
    log(f"题对全集 {len(pairs_all)}；样本 {n_all}")

    df = pd.read_csv(SRC, encoding="utf-8")
    cand = [(int(a[1:]) - 1, int(b[1:]) - 1) for a, b in
            zip(df.loc[df["pool"] == "candidate", "item_j"],
                df.loc[df["pool"] == "candidate", "item_k"])]
    rng = np.random.default_rng(R.BOOT_SEED_R5_MATCH)
    rows: list[dict] = []

    def add(**kw):
        kw.setdefault("reference", np.nan)
        kw.setdefault("effect", np.nan)
        rows.append(kw)

    # ---------------- 基准 ----------------
    mi_global = mi_vec(X, pairs_all)
    mi_global_train = mi_vec(X[tr], pairs_all)
    med_global = float(np.median(mi_global))
    occ_global = occupied_ratio(X, pairs_all)
    H_all = np.array([entropy(X[:, j]) for j in range(90)])
    nc_global = near_constant_share(X)
    mi_by_group, occ_by_group, H_by_group, nc_by_group = {}, {}, {}, {}
    for g in GROUPS:
        m = grp == g
        Xg = X[m]
        mi_by_group[g] = mi_vec(Xg, pairs_all)
        occ_by_group[g] = occupied_ratio(Xg, pairs_all)
        H_by_group[g] = np.array([entropy(Xg[:, j]) for j in range(90)])
        nc_by_group[g] = near_constant_share(Xg)

    # ---------------- D0 描述层 ----------------
    for name, v, n in ([("global_full(n=14371)", mi_global, n_all),
                        ("global_train(n=10060)", mi_global_train, len(tr))]
                       + [(f"{g}(n={int((grp == g).sum())})", mi_by_group[g],
                           int((grp == g).sum())) for g in GROUPS]):
        add(explanation_id="D0", mechanism="描述", prediction="—", condition=name, n=n,
            metric="median_MI", measured=float(np.median(v)),
            verdict="描述",
            note=f"p05={np.percentile(v, 5):.5f} p95={np.percentile(v, 95):.5f} "
                 f"max={v.max():.5f} frac>0.05={float((v > 0.05).mean()):.3f}")

    # ---------------- E1 样本量 ----------------
    for g in GROUPS:
        n_g = int((grp == g).sum())
        B = 200
        med = np.empty(B)
        above = np.zeros(len(pairs_all))
        for b in range(B):
            idx = rng.choice(n_all, size=n_g, replace=False)
            v = mi_vec(X[idx], pairs_all)
            med[b] = np.median(v)
            above += (v > mi_global)
        add(explanation_id="E1", mechanism="子样本量下降（等大小无放回抽样）",
            prediction="若下偏由样本量造成，随机子样本的 MI 中位数应低于全局；"
                       "反过来，插件式 MI 有 ≈(4×4)/(2n) nats 的**上偏**，"
                       "小样本应把 MI 估高而不是估低",
            condition=f"{g}(n={n_g})", n=n_g, metric="median_MI_of_size_n_subsample",
            measured=float(med.mean()), reference=med_global,
            effect=float(med.mean() - med_global),
            verdict="方向相反（不支持该解释）" if med.mean() >= med_global else "支持",
            note=f"B={B}；子样本 MI 高于全局 MI 的对数比例中位 "
                 f"{float(np.median(above / B)):.3f}；"
                 f"理论偏倚量级 +{16 / (2 * n_g):.5f} nats")

    # ---------------- E2 范围限制 ----------------
    for g in GROUPS:
        n_g = int((grp == g).sum())
        ratio_item = float(np.mean(H_by_group[g] / np.maximum(H_all, 1e-12)))
        add(explanation_id="E2", mechanism="范围限制（组内有效取值区间变窄）",
            prediction="若组内取值区间塌缩，可测到的关联上限随之下降，"
                       "此时'MI 低'部分是**不可测**而非'不存在'",
            condition=f"{g}(n={n_g})", n=n_g,
            metric="mean_item_entropy_ratio(H_group/H_all)",
            measured=ratio_item, reference=1.0, effect=ratio_item - 1.0,
            verdict=("支持（范围限制明显）" if ratio_item < 0.80
                     else "部分支持" if ratio_item < 0.95
                     else "不支持（边际分布未收缩）"),
            note=f"占用格比例 {occ_by_group[g]:.3f}（全局 {occ_global:.3f}）；"
                 f"近常数题（单值>90%）{nc_by_group[g]:.3f}（全局 {nc_global:.3f}）；"
                 f"注意：熵比可 >1（全样本是组间混合分布，混合通常抬高边际熵），"
                 f"故熵比只作辅助，判定以占用格比例为准")
        add(explanation_id="E2b", mechanism="范围限制 / 支撑集",
            prediction="组内 5×5 格占用率下降意味着同样 90 题对的「可比信息量」减少",
            condition=f"{g}(n={n_g})", n=n_g, metric="occupied_cell_ratio",
            measured=occ_by_group[g], reference=occ_global,
            effect=occ_by_group[g] - occ_global,
            verdict=("支持（支撑集收缩）" if occ_by_group[g] < occ_global - 0.1 else "较弱"),
            note=f"近常数题比例 {nc_by_group[g]:.3f}；占用格比例随 n 下降而来，"
                 f"跨组比较只能作**辅助**（n<500 的组天然填不满 25 格）")

    # ---------------- E3 条件化（真实组 vs 同大小伪组） ----------------
    for g in GROUPS:
        n_g = int((grp == g).sum())
        B = 100
        med_pseudo = np.empty(B)
        for b in range(B):
            idx = rng.permutation(n_all)[:n_g]
            med_pseudo[b] = np.median(mi_vec(X[idx], pairs_all))
        real = float(np.median(mi_by_group[g]))
        add(explanation_id="E3", mechanism="条件化偏倚（分组变量是题目取值的函数）",
            prediction="真实组与同大小伪组只差「分组是否由题目派生」；"
                       "若两者差值显著为负，则组内 MI 低主要是**按题目派生变量分层**造成的",
            condition=f"{g}(n={n_g})", n=n_g, metric="median_MI_real_group − median_MI_pseudo_group",
            measured=real, reference=float(med_pseudo.mean()),
            effect=real - float(med_pseudo.mean()),
            verdict="支持（条件化是主要机制）" if real < float(med_pseudo.mean()) - 0.005
            else "不支持",
            note=f"伪组 B={B}，中位 MI {float(med_pseudo.mean()):.5f}；"
                 f"此差已扣掉样本量与估计偏倚（两者同大小）")
    # 更温和的题目派生分层：total 五分位
    q5 = pd.qcut(pd.Series(total).rank(method="first"), 5, labels=False).to_numpy()
    w = np.array([(q5 == b).sum() for b in range(5)], float)
    w = w / w.sum()
    mi_q5 = (w[:, None] * np.vstack([mi_vec(X[q5 == b], pairs_all) for b in range(5)])).sum(axis=0)
    add(explanation_id="E3b", mechanism="条件化（按严重度 total 五分位分层）",
        prediction="若「共同严重度因子」是主因，按 total 分层后 MI 应大幅下降",
        condition="total 五分位合并(n=14371)", n=n_all,
        metric="median_MI_within_total_quintile", measured=float(np.median(mi_q5)),
        reference=med_global, effect=float(np.median(mi_q5) - med_global),
        verdict="支持（严重度解释大部分）" if np.median(mi_q5) < 0.5 * med_global
        else "证据不足",
        note="比「按 R0 群体分层」更细、且不直接用标签组合；"
             f"降幅 {(np.median(mi_q5) / med_global - 1):.1%}")

    # ---------------- E4 离散化 ----------------
    Xb = (X >= 1).astype(np.int64)
    mi_bin_global = np.array([mi_codes(Xb[:, j], Xb[:, k], 2, 2) for j, k in pairs_all])
    ratio5_global = 1.0
    ratio2_global = 1.0
    for g in GROUPS:
        m = grp == g
        Xgb = Xb[m]
        v2 = np.array([mi_codes(Xgb[:, j], Xgb[:, k], 2, 2) for j, k in pairs_all])
        ratio5 = float(np.median(mi_by_group[g]) / med_global)
        ratio2 = float(np.median(v2) / np.median(mi_bin_global)) if np.median(mi_bin_global) else np.nan
        add(explanation_id="E4", mechanism="离散化损失（5 档 vs 2 档）",
            prediction="离散化对全局与组内同等作用；若'组内/全局'比值在两档下接近，"
                       "则它不是组间差异的成因",
            condition=f"{g}(n={int(m.sum())})", n=int(m.sum()),
            metric="ratio(组内/全局) @5档 与 @2档",
            measured=ratio5, reference=ratio2, effect=ratio5 - ratio2,
            verdict="不解释组间差异（两种分辨率同向）" if abs(ratio5 - ratio2) < 0.1
            else "分辨率敏感（需注明）",
            note=f"5 档比值 {ratio5:.4f}；2 档比值 {ratio2:.4f}；"
                 f"绝对水平 5 档中位 {float(np.median(mi_by_group[g])):.5f} vs 2 档 "
                 f"{float(np.median(v2)):.5f}")

    # ---------------- E5 共同严重度因子 ----------------
    dec = pd.qcut(pd.Series(total).rank(method="first"), 10, labels=False).to_numpy()
    for g in GROUPS:
        m = grp == g
        num, den, used = np.zeros(len(pairs_all)), 0.0, 0
        for z in range(10):
            zm = m & (dec == z)
            nz = int(zm.sum())
            if nz < 80:
                continue
            used += 1
            num += nz * mi_vec(X[zm], pairs_all)
            den += nz
        if den == 0:
            continue
        cmi = num / den
        add(explanation_id="E5", mechanism="控制严重度（组内再按 total 十分位分层）",
            prediction="若组内关联完全由共同严重度因子造成，控制严重度后组内 MI 应接近 0",
            condition=f"{g}×total 十分位（可用层 {used}）", n=int(den),
            metric="median_conditional_MI", measured=float(np.median(cmi)),
            reference=float(np.median(mi_by_group[g])),
            effect=float(np.median(cmi) - np.median(mi_by_group[g])),
            verdict="接近 0（与共同严重度解释一致）" if np.median(cmi) < 0.005
            else "未归零（共同严重度不足以解释全部关联）",
            note=f"未分层组内中位 {float(np.median(mi_by_group[g])):.5f}，"
                 f"全局中位 {med_global:.5f}；分层同时压低样本量与范围，"
                 f"故只能作为**上界方向**的证据")

    # ---------------- E5b 置换零分布 ----------------
    for g in list(GROUPS) + [None]:
        m = np.ones(n_all, bool) if g is None else (grp == g)
        if int(m.sum()) < 300:
            continue
        Xg = X[m]
        obs = mi_vec(Xg, cand)
        null = np.empty((100, len(cand)))
        for b in range(100):
            # 逐列独立打乱（每一列都是一次独立置换）→ 边际分布不变、题目间配对被打散
            Xp = np.empty_like(Xg)
            for j in range(Xg.shape[1]):
                Xp[:, j] = Xg[rng.permutation(len(Xg)), j]
            null[b] = mi_vec(Xp, cand)
        nm = null.mean(axis=0)
        p95 = np.percentile(null, 95, axis=0)
        diff = obs - nm
        add(explanation_id="E5b", mechanism="置换零分布（逐列独立打乱，边际不变）",
            prediction="若组内 MI 只是有限样本噪声，应落在零分布内",
            condition=(f"{g}(n={int(m.sum())})" if g else f"global_full(n={n_all})")
            + f"，{len(cand)} 个候选对",
            n=int(m.sum()), metric="mean(MI_obs − MI_null_mean)",
            measured=float(diff.mean()), reference=0.0, effect=float(diff.mean()),
            verdict=("高于零分布" if diff.mean() > 0 else "不高于零分布")
            + f"（{int((obs > p95).sum())}/{len(cand)} 对超过 p95）",
            note=f"obs 中位 {float(np.median(obs)):.5f}；null 中位 {float(np.median(nm)):.5f}；"
                 f"obs>null_p95 的对数 {int((obs > p95).sum())}/{len(cand)}")

    out = pd.DataFrame(rows)
    R.write_csv(out, OUT / "r5_mi_explanations.csv")
    log("R5 MI 解释表完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
