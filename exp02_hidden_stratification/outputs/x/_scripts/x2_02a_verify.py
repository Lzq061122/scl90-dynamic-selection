"""X2 独立复核 · 02A：同特异度约束、分组召回重算、控制变量（MH）重算。

不复用 a_01_analyze.py / ab_common.py 的指标与统计函数：
- 阈值：自己按「calib 阴性分数的（1-spec）分位、取满足约束的最小观测阈值」重写；
- Platt：自己用 sklearn LogisticRegression(C=1e6) 在 logit(p) 上拟合；
- MH：自己写 Σw_s·d_s/Σw_s，w_s = n_A n_B/(n_A+n_B)；p 用**整簇**重排的随机化检验；
- 共同支撑：自己按 G3/G7 在各层是否同时存在逐层统计。

概率轨迹来自 `outputs/cache/ab/*.npz`（a_00_run.py 的原始逐人轨迹），因此这是
「用原始轨迹重算聚合」而非「引用聚合表」。

运行：
    $env:PYTHONPATH = "exp02_hidden_stratification\\src;exp02_hidden_stratification\\scripts"
    python exp02_hidden_stratification/outputs/x/_scripts/x2_02a_verify.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve()
XDIR = HERE.parents[1]                       # outputs/x
EXP02 = HERE.parents[3]                      # exp02_hidden_stratification
sys.path.insert(0, str(EXP02 / "src"))
sys.path.insert(0, str(EXP02 / "scripts"))
DETAIL = XDIR / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)

import exp02.config as C                     # noqa: E402
import exp02.data as D                       # noqa: E402
import ab_common as AB                       # noqa: E402  （只用它的缓存读取与上下文装配）

SPEC = 0.90
TOL = 0.01
POLICIES = ("static_greedy", "fixed_high_value", "original_order")
SEED = C.SPLIT_SEED


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p)).reshape(-1, 1)


def my_platt_fit(p, y):
    m = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    m.fit(logit(p), np.asarray(y).astype(int))
    return m


def my_platt_apply(m, p):
    return m.predict_proba(logit(p))[:, 1]


def my_threshold(y_cal, s_cal, spec):
    """calib 上「满足特异度下限的最小阈值」；候选=观测分数 ∪ {max 之上一点}。"""
    y = np.asarray(y_cal).astype(int)
    s = np.asarray(s_cal, float)
    neg = np.sort(s[y == 0])
    cands = np.append(np.unique(s), np.nextafter(s.max(), np.inf))
    spec_at = np.searchsorted(neg, cands, side="left") / neg.size
    ok = np.where(spec_at >= spec - 1e-12)[0]
    j = int(ok[0])
    return float(cands[j]), float(spec_at[j])


def my_recall(y, pred, mask):
    m = np.asarray(mask, bool)
    return float(np.asarray(pred)[m].mean()) if m.any() else float("nan")


def my_mh(pred, mask_a, mask_b, strata):
    """MH 加权风险差；返回 (point, 用到的层数, 每层 n_A/n_B)。"""
    h = np.asarray(pred, float)
    a = np.asarray(mask_a, bool)
    b = np.asarray(mask_b, bool)
    lab = np.asarray(strata, dtype=object)
    num = den = 0.0
    used = 0
    cells = []
    for lv in pd.unique(lab[a | b]):
        ma, mb = a & (lab == lv), b & (lab == lv)
        na, nb = int(ma.sum()), int(mb.sum())
        cells.append(dict(level=lv, n_a=na, n_b=nb))
        if na == 0 or nb == 0:
            continue
        used += 1
        w = na * nb / (na + nb)
        num += w * (h[ma].mean() - h[mb].mean())
        den += w
    return (float(num / den) if den > 0 else float("nan")), used, cells


def my_cluster_perm(pred, clusters, mask_a, mask_b, reps=500, seed=20261124):
    """整簇重排 A/B 归属的随机化 p（两组互斥）；stat = 风险差。"""
    h = np.asarray(pred, float)
    cl = np.asarray(clusters, dtype=object)
    uniq, inv = np.unique(cl, return_inverse=True)
    U = uniq.size
    a, b = np.asarray(mask_a, bool), np.asarray(mask_b, bool)
    n_a = np.bincount(inv[a], minlength=U).astype(float)
    h_a = np.bincount(inv[a], weights=h[a], minlength=U)
    n_b = np.bincount(inv[b], minlength=U).astype(float)
    h_b = np.bincount(inv[b], weights=h[b], minlength=U)
    used = (n_a + n_b) > 0
    n, hh, is_a = (n_a + n_b)[used], (h_a + h_b)[used], (n_a[used] > 0)
    point = hh[is_a].sum() / n[is_a].sum() - hh[~is_a].sum() / n[~is_a].sum()
    k = int(is_a.sum())
    rng = np.random.default_rng(seed)
    sel = np.zeros((reps, n.size), dtype=bool)
    idx = np.argpartition(rng.random((reps, n.size)), k - 1, axis=1)[:, :k]
    np.put_along_axis(sel, idx, True, axis=1)
    vals = np.array([hh[r].sum() / n[r].sum() - hh[~r].sum() / n[~r].sum()
                     for r in sel])
    p = (np.sum(np.abs(vals) >= abs(point)) + 1) / (vals.size + 1)
    return float(point), float(p), int(uniq.size)


def main():
    out = {}
    ctx = AB.build_ctx(with_hgb=False, verbose=True)
    ds, st = ctx.ds, ctx.strata
    ids = ctx.ids
    st_cal = st.iloc[ids["calib"]].reset_index(drop=True)
    st_val = st.iloc[ids["val"]].reset_index(drop=True)
    y_cal = st_cal["y"].to_numpy(int)
    y_val = st_val["y"].to_numpy(int)
    cl_val = np.asarray(ds.pattern_hash[ids["val"]], dtype=object)

    rows, mh_rows, support = [], [], []
    for pol in POLICIES:
        tag_c = AB.run_tag(pol, "calib", SEED, AB.K_MAX)
        tag_v = AB.run_tag(pol, "val", SEED, AB.K_MAX)
        rc, rv = AB.load_run(tag_c), AB.load_run(tag_v)
        assert np.array_equal(rc.ids, ids["calib"]) and np.array_equal(rv.ids, ids["val"])
        for k in (5, 20, 40):
            cal = my_platt_fit(rc.p[:, k], y_cal)
            s_cal = my_platt_apply(cal, rc.p[:, k])
            thr, spec_cal = my_threshold(y_cal, s_cal, SPEC)
            s_val = my_platt_apply(cal, rv.p[:, k])
            pred = (s_val >= thr).astype(np.int8)
            neg = y_val == 0
            spec_val = 1 - pred[neg].mean()
            g = st_val["group"].to_numpy(dtype=object)
            rec = {}
            for grp in ("G0", "G2", "G3", "G5", "G6", "G7"):
                m = (g == grp) & (y_val == 1)
                if m.any():
                    rec[grp] = my_recall(y_val, pred, m)
            primary = {k2: v for k2, v in rec.items() if k2 in ("G3", "G7")}
            worst = min(primary, key=primary.get)
            rows.append(dict(policy=pol, K=k, threshold=thr, spec_calib=spec_cal,
                             spec_val=spec_val, spec_dev=spec_val - SPEC,
                             spec_within_tol=bool(abs(spec_val - SPEC) <= TOL),
                             recall_all=float(pred[y_val == 1].mean()),
                             G3=rec.get("G3"), G7=rec.get("G7"),
                             G5=rec.get("G5"), G6=rec.get("G6"), G2=rec.get("G2"),
                             worst_group=worst, worst_recall=rec[worst]))
            # 未调整差 + MH（flip_bin / severity）
            ma, mb = (g == "G3"), (g == "G7")
            p_un, p_perm, ncl = my_cluster_perm(pred, cl_val, ma, mb)
            mh_flip, used_flip, cells_flip = my_mh(pred, ma, mb,
                                                   st_val["flip_bin"].to_numpy(dtype=object))
            mh_sev, used_sev, cells_sev = my_mh(pred, ma, mb,
                                                st_val["severity_quintile"].to_numpy(int))
            mh_both_lab = np.asarray([f"{a}|{b}" for a, b in zip(
                st_val["flip_bin"].to_numpy(dtype=object),
                st_val["severity_quintile"].to_numpy(int))], dtype=object)
            mh_both, used_both, cells_both = my_mh(pred, ma, mb, mh_both_lab)
            mh_rows.append(dict(policy=pol, K=k, unadj_point=p_un, unadj_p=p_perm,
                                n_clusters=ncl,
                                mh_flip_point=mh_flip, mh_flip_strata_used=used_flip,
                                mh_flip_coverage_G3=float(
                                    sum(c["n_a"] for c in cells_flip
                                        if c["n_a"] > 0 and c["n_b"] > 0) / ma.sum()),
                                mh_flip_coverage_G7=float(
                                    sum(c["n_b"] for c in cells_flip
                                        if c["n_a"] > 0 and c["n_b"] > 0) / mb.sum()),
                                mh_sev_point=mh_sev, mh_sev_strata_used=used_sev,
                                mh_both_point=mh_both, mh_both_strata_used=used_both,
                                mh_flip_cells=json.dumps(cells_flip, ensure_ascii=False),
                                mh_sev_cells=json.dumps(cells_sev, ensure_ascii=False)))
    df = pd.DataFrame(rows)
    dfm = pd.DataFrame(mh_rows)
    df.to_csv(DETAIL / "x2_02a_recomputed.csv", index=False, encoding="utf-8")
    dfm.to_csv(DETAIL / "x2_02a_mh_recomputed.csv", index=False, encoding="utf-8")

    # ---- 共同支撑（自己逐层数 G3/G7 是否同时存在）----
    g = st_val["group"].to_numpy(dtype=object)
    for scheme, lab in (("flip_bin", st_val["flip_bin"].to_numpy(dtype=object)),
                        ("severity", st_val["severity_quintile"].to_numpy(int)),
                        ("flip_x_severity", np.asarray(
                            [f"{a}|{b}" for a, b in zip(
                                st_val["flip_bin"].to_numpy(dtype=object),
                                st_val["severity_quintile"].to_numpy(int))], dtype=object))):
        n_shared = n_g3_shared = n_g7_shared = 0
        levels = []
        for lv in pd.unique(lab[g != "G0"]):
            n3 = int(((lab == lv) & (g == "G3")).sum())
            n7 = int(((lab == lv) & (g == "G7")).sum())
            levels.append(dict(level=str(lv), n_G3=n3, n_G7=n7,
                               shared=bool(n3 > 0 and n7 > 0)))
            if n3 > 0 and n7 > 0:
                n_shared += 1
                n_g3_shared += n3
                n_g7_shared += n7
        support.append(dict(scheme=scheme, n_levels=len(levels), n_cells_shared=n_shared,
                            share_G3_in_shared=n_g3_shared / max(1, int((g == "G3").sum())),
                            share_G7_in_shared=n_g7_shared / max(1, int((g == "G7").sum())),
                            levels=json.dumps(levels, ensure_ascii=False)))
    dfs = pd.DataFrame(support)
    dfs.to_csv(DETAIL / "x2_02a_support_recomputed.csv", index=False, encoding="utf-8")

    out["n_ctx"] = dict(fit=int(ids["fit"].size), calib=int(ids["calib"].size),
                        val=int(ids["val"].size))
    out["recomputed"] = df.to_dict("records")
    out["mh"] = dfm.to_dict("records")
    out["support"] = dfs.drop(columns=["levels"]).to_dict("records")

    # ---- 对账 ----
    A = EXP02 / "outputs" / "a"
    ov = pd.read_csv(A / "a_overall_by_budget.csv")
    gr = pd.read_csv(A / "a_group_recall.csv")
    sc = pd.read_csv(A / "a_severity_controlled.csv")
    cs = pd.read_csv(A / "a_common_support.csv")
    rec = []
    for _, r in df.iterrows():
        o = ov[(ov["policy"] == r["policy"]) & (ov["K"] == r["K"])
               & (ov["spec_target"] == SPEC)]
        if not len(o):
            continue
        o = o.iloc[0]
        rec.append(dict(table="a_overall_by_budget.csv", key=f"{r['policy']}/K={r['K']}",
                        metric="threshold_from_calib", claimed=float(o["threshold_from_calib"]),
                        recomputed=r["threshold"], diff=abs(float(o["threshold_from_calib"])
                                                           - r["threshold"])))
        rec.append(dict(table="a_overall_by_budget.csv", key=f"{r['policy']}/K={r['K']}",
                        metric="recall", claimed=float(o["recall"]),
                        recomputed=r["recall_all"],
                        diff=abs(float(o["recall"]) - r["recall_all"])))
        rec.append(dict(table="a_overall_by_budget.csv", key=f"{r['policy']}/K={r['K']}",
                        metric="specificity", claimed=float(o["specificity"]),
                        recomputed=r["spec_val"],
                        diff=abs(float(o["specificity"]) - r["spec_val"])))
        rec.append(dict(table="a_overall_by_budget.csv", key=f"{r['policy']}/K={r['K']}",
                        metric="worst_group_recall", claimed=float(o["worst_group_recall"]),
                        recomputed=r["worst_recall"],
                        diff=abs(float(o["worst_group_recall"]) - r["worst_recall"])))
        rec.append(dict(table="a_overall_by_budget.csv", key=f"{r['policy']}/K={r['K']}",
                        metric="spec_within_tol", claimed=float(bool(o["spec_within_tol"])),
                        recomputed=float(bool(r["spec_within_tol"])),
                        diff=float(bool(o["spec_within_tol"]) != bool(r["spec_within_tol"]))))
        for grp in ("G3", "G7"):
            q = gr[(gr["policy"] == r["policy"]) & (gr["K"] == r["K"])
                   & (gr["group"] == grp) & (gr["spec_target"] == SPEC)
                   & (gr["kind"] == "primary")]
            if len(q) and pd.notna(r[grp]):
                rec.append(dict(table="a_group_recall.csv", key=f"{r['policy']}/K={r['K']}/{grp}",
                                metric="recall", claimed=float(q.iloc[0]["recall"]),
                                recomputed=r[grp],
                                diff=abs(float(q.iloc[0]["recall"]) - r[grp])))
    for _, r in dfm.iterrows():
        q = sc[(sc["policy"] == r["policy"]) & (sc["K"] == r["K"])
               & (sc["contrast"] == "G3_vs_G7") & (sc["spec_target"] == SPEC)]
        for adj, mine in (("none", r["unadj_point"]), ("flip_bin", r["mh_flip_point"]),
                          ("severity", r["mh_sev_point"]), ("both", r["mh_both_point"])):
            qq = q[q["adjust"] == adj]
            if not len(qq):
                continue
            claim = qq.iloc[0]["point"]
            rec.append(dict(table="a_severity_controlled.csv",
                            key=f"{r['policy']}/K={r['K']}/G3_vs_G7/{adj}",
                            metric="point", claimed=(float(claim) if pd.notna(claim) else np.nan),
                            recomputed=(float(mine) if np.isfinite(mine) else np.nan),
                            diff=(abs(float(claim) - float(mine))
                                  if pd.notna(claim) and np.isfinite(mine) else np.nan)))
    for _, r in dfs.iterrows():
        q = cs[cs["scheme"] == r["scheme"]]
        if not len(q):
            continue
        q = q.iloc[0]
        rec.append(dict(table="a_common_support.csv", key=r["scheme"],
                        metric="n_cells_shared", claimed=int(q["n_cells_shared"]),
                        recomputed=int(r["n_cells_shared"]),
                        diff=abs(int(q["n_cells_shared"]) - int(r["n_cells_shared"]))))
        rec.append(dict(table="a_common_support.csv", key=r["scheme"],
                        metric="share_G3_in_shared", claimed=float(q["share_G3_in_shared"]),
                        recomputed=float(r["share_G3_in_shared"]),
                        diff=abs(float(q["share_G3_in_shared"]) - r["share_G3_in_shared"])))
    dfr = pd.DataFrame(rec)
    dfr["tolerance"] = 1e-6
    dfr["verdict"] = np.where(dfr["diff"].isna(), "n/a",
                              np.where(dfr["diff"] <= 1e-6, "pass", "fail"))
    dfr.to_csv(DETAIL / "x2_02a_reconcile.csv", index=False, encoding="utf-8")
    out["reconcile"] = dict(n=len(dfr), max_diff=float(dfr["diff"].max(skipna=True)),
                            n_fail=int((dfr["verdict"] == "fail").sum()),
                            fail_rows=dfr[dfr["verdict"] == "fail"].to_dict("records"))
    (DETAIL / "x2_02a_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 240)
    print("\n== 重算（阈值/特异度/分组召回）==")
    print(df[["policy", "K", "threshold", "spec_calib", "spec_val", "spec_dev",
              "spec_within_tol", "recall_all", "G3", "G7", "worst_group",
              "worst_recall"]].to_string(index=False))
    print("\n== 重算（未调整 vs MH）==")
    print(dfm[["policy", "K", "unadj_point", "unadj_p", "mh_flip_point",
               "mh_flip_strata_used", "mh_flip_coverage_G3", "mh_flip_coverage_G7",
               "mh_sev_point", "mh_sev_strata_used"]].to_string(index=False))
    print("\n== 共同支撑（我自己数）==")
    print(dfs.drop(columns=["levels"]).to_string(index=False))
    print("\n== 对账 ==")
    print(dfr.groupby(["table", "verdict"]).size().to_string())
    if out["reconcile"]["n_fail"]:
        print(dfr[dfr["verdict"] == "fail"].to_string(index=False))


if __name__ == "__main__":
    main()
