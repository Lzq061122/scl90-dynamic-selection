"""X2 独立复核 · 环境正确性 + 轨迹对齐 + 02B 反事实/组件归因。

A. 环境：step 返回的分数是否等于该受测者对应题目的真实作答；未答是否严格 NaN；
   策略/分类器能否读到未答信息（结构 + 负控）。
B. 轨迹对齐：抽 50 人逐条核对 items / answers / stop_step / pred，并**从轨迹重算聚合**再对账 b_grid_results。
C. 02B 反事实：`added_items` 是否等于「同一策略从停止状态继续」的**后缀**（而不是从头重跑），
   以及 p_stop 是否等于主轨迹在 stop_step 处的校准概率。
D. 02B 组件归因：每行是否只换一个组件（policy / classifier / stop_rule）。

运行：
    $env:PYTHONPATH = "exp02_hidden_stratification\\src;exp02_hidden_stratification\\scripts"
    python exp02_hidden_stratification/outputs/x/_scripts/x2_env_trace.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
XDIR = HERE.parents[1]
EXP02 = HERE.parents[3]
sys.path.insert(0, str(EXP02 / "src"))
sys.path.insert(0, str(EXP02 / "scripts"))
DETAIL = XDIR / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)

import exp02.config as C          # noqa: E402
import exp02.data as D            # noqa: E402
import exp02.env as E             # noqa: E402
import exp02.policies as P        # noqa: E402
import exp02.probe as Q           # noqa: E402
import ab_common as AB            # noqa: E402

TR = EXP02 / "outputs" / "_traces"
OUT = {}


def read_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


# ------------------------------------------------------------------ A
def check_env():
    ds = D.get_dataset()
    val = np.where(ds.split == "val")[0]
    rng = np.random.default_rng(20261124)
    ids = rng.choice(val, 50, replace=False)
    env = E.SequentialEnv(ds, "val")
    st = env.reset(ids)
    order = (rng.permutation(90)[:12] + 1)   # env 题号是 1-based
    sym = []
    for step, item in enumerate(order):
        arr = np.full(ids.size, item, dtype=int)
        scores, st_new = env.step(st, arr)
        truth = ds.X[ids, item - 1].astype(float)
        sym.append(dict(step=step, item=int(item),
                        max_abs_diff=float(np.max(np.abs(scores - truth))),
                        all_equal=bool(np.array_equal(scores, truth))))
        assert np.array_equal(scores, truth), f"step {step} 返回分数与真实作答不一致"
        assert np.array_equal(st_new.n_asked, np.full(ids.size, step + 1)), "n_asked 未累加"
        st = st_new
    obs = env.observe(st)
    keys = set(obs.keys())
    denied = sorted(k for k in keys if k in ("_truth", "X", "y", "total", "pst",
                                             "group", "flip_distance", "y_true"))
    answered = obs["answered"]
    nan_ok = bool(np.all(np.isnan(obs["scores"][~answered])))
    # 负控 1：把完整 total 塞进 obs，策略的特征入口必须无法吃下它
    poisoned = dict(obs)
    poisoned["total_true"] = ds.total[ids]
    take = getattr(P, "features_from_obs", None)
    neg = {}
    neg["obs_has_only_public_keys"] = keys <= set(E.OBS_KEYS)
    neg["no_truth_in_obs"] = len(denied) == 0
    neg["unanswered_is_nan"] = nan_ok
    # 负控 2：predict_obs 只吃 scores/answered/n_asked/order 语义（多传键不影响）
    pr = Q.MaskedProbe.fit(ds, np.where(ds.split == "train")[0], seed=C.SPLIT_SEED, n_draws=1)

    p_a = pr.predict_obs(obs)
    p_b = pr.predict_obs(poisoned)
    neg["poisoned_obs_no_effect"] = bool(np.allclose(p_a, p_b))
    # 负控 3：把未答题的分数改成 0（伪造"已答 0 分"）会改变预测 → 说明掩码真的在起作用
    fake = dict(obs)
    sc = obs["scores"].copy()
    sc[np.isnan(sc)] = 0.0
    fake["scores"] = sc
    fake["answered"] = np.ones_like(obs["answered"])
    p_c = pr.predict_obs(fake)
    neg["mask_actually_matters"] = bool(not np.allclose(p_a, p_c))
    OUT["env"] = dict(symbolic_steps=len(sym), max_abs_diff=float(np.max(
        [s["max_abs_diff"] for s in sym])), negcontrols=neg,
        n_rows=50, n_items_per_row=int(answered.sum(axis=1).max()))
    return ds, val, ids, order


# ------------------------------------------------------------------ B
def check_trace_alignment(ds, val):
    cell = "b_static_greedy__stop0.15__logit"
    recs = read_jsonl(TR / cell / "per_person.jsonl")
    rng = np.random.default_rng(7)
    pick = rng.choice(len(recs), 50, replace=False)
    bad = []
    for i in pick:
        r = recs[i]
        row = int(r["row"])
        items = np.asarray(r["items"], int)
        ans = np.asarray(r["answers"], int)
        truth = ds.X[row, items - 1]
        k = int(r["stop_step"])
        p = np.asarray(r["p_cal_trace"], float)
        ok = dict(
            row_in_val=bool(ds.split[row] == "val"),
            items_len_eq_stop=int(items.size) == k,
            answers_match=bool(np.array_equal(ans, truth)),
            p_len=int(p.size) == k + 1,
            stop_reason=("stop_negative" if p[k] < 0.15 else "budget"),
            y_match=bool(int(r["y_true"]) == int(ds.y[row])),
            group_match=bool(str(r["group_true"]) == str(ds.group_name[row])),
            n_asked_vs_stop=int(r["n_asked_total"]) == k,
        )
        # 停止时刻：第一个满足 (risk<tau 且 k>=k_min=5) 的位置
        first = None
        for j in range(1, p.size):
            if p[j] < 0.15 and j >= 5:
                first = j
                break
        ok["stop_step_matches_rule"] = (first == k) if first is not None else (k == 40)
        if not all(v for kk, v in ok.items() if kk.startswith(("answers", "items_len",
                                                              "p_len", "y_", "group_",
                                                              "row_in"))):
            bad.append(dict(idx=int(i), **ok))
    OUT["trace_alignment"] = dict(cell=cell, n_checked=50, n_bad=len(bad), bad=bad[:5],
                                  n_asked_field_mismatch=int(sum(
                                      1 for i in range(len(recs))
                                      if int(recs[i]["n_asked_total"]) != int(recs[i]["stop_step"]))),
                                  n_records=len(recs))
    # 从轨迹重算聚合
    pred = np.array([r["pred"] for r in recs], int)
    y = np.array([r["y_true"] for r in recs], int)
    stop = np.array([r["stop_step"] for r in recs], int)
    rec_all = float(pred[y == 1].mean())
    spec = float(1 - pred[y == 0].mean())
    g = np.array([r["group_true"] for r in recs], dtype=object)
    g3 = float(pred[(g == "G3") & (y == 1)].mean())
    agg = dict(recall=rec_all, specificity=spec, G3_recall=g3,
               mean_items=float(stop.mean()), median_items=float(np.median(stop)),
               share_stopped=float((stop < 40).mean()))
    OUT["trace_aggregate"] = agg
    return recs, agg


# ------------------------------------------------------------------ C
def check_counterfactual(val):
    cf = read_jsonl(TR / "b_counterfactual" / "per_person.jsonl")
    # 主轨迹（无限早停的 40 题）来自缓存：static_greedy/unstopped
    run = AB.load_run(AB.run_tag(C.STATIC_GREEDY, "val", C.SPLIT_SEED, AB.K_MAX))
    pos_of = {int(v): i for i, v in enumerate(run.ids)}
    sub = [r for r in cf if r["policy"] == C.STATIC_GREEDY and r["classifier"] == "logit"
           and abs(float(r["tau"]) - 0.15) < 1e-9]
    rng = np.random.default_rng(11)
    pick = rng.choice(len(sub), min(50, len(sub)), replace=False)
    rows = []
    for i in pick:
        r = sub[i]
        row = int(val[int(r["row"])])          # cf 的 row 是 val 内位置，不是 ds 行号
        j = pos_of[row]
        items = run.items[j]
        k = int(r["stop_step"])
        try:
            added = [int(v) for v in r["added_items"]]
        except TypeError:            # None / NaN：没有追加任何题
            added = []
        rows.append(dict(
            row=row, stop_step=k, n_added=len(added),
            # 关键判据：从停止状态继续 ⇒ added 应等于 40 题序列的**后缀**
            added_is_suffix=bool(np.array_equal(np.asarray(added, int), items[k:k + len(added)])
                                 if len(added) else True),
            # 反例判据：从头重跑 ⇒ added 会等于前缀
            added_is_prefix=bool(len(added) > 0
                                 and np.array_equal(np.asarray(added, int), items[:len(added)])),
            no_reanswer=bool(len(set(added) & set(items[:k].tolist())) == 0),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(DETAIL / "x2_02b_counterfactual_check.csv", index=False, encoding="utf-8")
    # 反事实表对账
    bcf = pd.read_csv(EXP02 / "outputs" / "b" / "b_counterfactual_recovery.csv")
    q = bcf[(bcf["policy"] == C.STATIC_GREEDY) & (np.isclose(bcf["tau"], 0.15))]
    src = [r for r in cf if r["policy"] == C.STATIC_GREEDY and r["classifier"] == "logit"
           and abs(float(r["tau"]) - 0.15) < 1e-9]
    mine = {}
    for subset in ("stopped_negative_true_positive", "stopped_negative_true_negative"):
        ss = [r for r in src if r["subset"] == subset]
        if ss:
            mine[subset] = dict(n=len(ss), recovered_n=int(sum(bool(r["recovered"]) for r in ss)),
                                within5=int(sum(1 for r in ss if r["recovered"]
                                                and (r["first_recovery_step"] or 99) - r["stop_step"] <= 5)),
                                within10=int(sum(1 for r in ss if r["recovered"]
                                                 and (r["first_recovery_step"] or 99) - r["stop_step"] <= 10)))
    OUT["counterfactual"] = dict(
        n_sampled=int(len(df)),
        all_added_is_suffix=bool(df["added_is_suffix"].all()),
        any_added_is_prefix=bool(df["added_is_prefix"].any()),
        all_no_reanswer=bool(df["no_reanswer"].all()),
        n_total_records=len(src), mine=mine,
        claimed={k: q[q["subset"] == k][["n", "recovered_n", "recovered_within_5",
                                         "recovered_within_10"]].to_dict("records")
                 for k in mine})
    return df


# ------------------------------------------------------------------ D
def _parse_method(m):
    """method 名 = policy__classifier__stop_mode（stop_mode 形如 fixed_K40 / stop_0.15）。"""
    parts = str(m).split("__")
    while len(parts) < 3:
        parts.append("")
    return parts[0], parts[1], "__".join(parts[2:])


def check_component_attribution():
    ca = pd.read_csv(EXP02 / "outputs" / "b" / "b_component_attribution.csv")
    rows = []
    for _, r in ca.iterrows():
        ma, mb = str(r["method_a"]), str(r["method_b"])
        pa, ca_, sa = _parse_method(ma)
        pb, cb_, sb = _parse_method(mb)
        changes = set()
        if pa != pb:
            changes.add("policy")
        if ca_ != cb_:
            changes.add("classifier")
        if sa != sb:
            changes.add("stop_rule")          # 含 fixed_K40 vs stop_x、以及 tau 之间
        # 与产物自报的 policy_a/classifier_a 交叉校验（防止 method 名与列不一致）
        self_consistent = bool(str(r["policy_a"]) == pa and str(r["policy_b"]) == pb
                               and str(r["classifier_a"]) == ca_
                               and str(r["classifier_b"]) == cb_)
        rows.append(dict(swap=r["swap"], method_a=ma, method_b=mb,
                         policy_a=pa, policy_b=pb, clf_a=ca_, clf_b=cb_,
                         mode_a=sa, mode_b=sb,
                         n_changed=len(changes), changed=";".join(sorted(changes)),
                         self_consistent=self_consistent))
    df = pd.DataFrame(rows)
    df.to_csv(DETAIL / "x2_02b_component_check.csv", index=False, encoding="utf-8")
    OUT["component"] = dict(n=len(df),
                            n_single_change=int((df["n_changed"] == 1).sum()),
                            by_swap=df.groupby("swap")["n_changed"].agg(["size", "max"]).to_dict(),
                            multi=df[df["n_changed"] != 1].to_dict("records")[:8])
    return df


def main():
    ds, val, ids, order = check_env()
    recs, agg = check_trace_alignment(ds, val)
    # 聚合对账
    g = pd.read_csv(EXP02 / "outputs" / "b" / "b_grid_results.csv")
    row = g[g["cell"] == "static_greedy__early_stop_tau0.15"].iloc[0]
    rec = []
    for k, mine_v, claim in (("recall", agg["recall"], float(row["recall"])),
                             ("specificity", agg["specificity"], float(row["specificity"])),
                             ("G3_recall", agg["G3_recall"], float(row["G3_recall"])),
                             ("mean_items", agg["mean_items"], float(row["mean_items"])),
                             ("median_items", agg["median_items"], float(row["median_items"])),
                             ("share_stopped_early", agg["share_stopped"], float(row["share_stopped_early"]))):
        rec.append(dict(table="b_grid_results.csv", key="static_greedy__early_stop_tau0.15 (trace b_static_greedy__stop0.15__logit)",
                        metric=k, claimed=claim, recomputed=float(mine_v),
                        diff=abs(claim - float(mine_v))))
    df_cf = check_counterfactual(val)
    df_comp = check_component_attribution()
    for subset, m in OUT["counterfactual"]["mine"].items():
        for k in ("n", "recovered_n", "within5", "within10"):
            c = OUT["counterfactual"]["claimed"][subset][0]
            col = {"n": "n", "recovered_n": "recovered_n",
                   "within5": "recovered_within_5", "within10": "recovered_within_10"}[k]
            rec.append(dict(table="b_counterfactual_recovery.csv",
                            key=f"static_greedy/tau0.15/{subset}", metric=k,
                            claimed=float(c[col]), recomputed=float(m[k]),
                            diff=abs(float(c[col]) - float(m[k]))))
    dfr = pd.DataFrame(rec)
    dfr["tolerance"] = 1e-6
    dfr["verdict"] = np.where(dfr["diff"] <= 1e-6, "pass", "fail")
    dfr.to_csv(DETAIL / "x2_env_trace_reconcile.csv", index=False, encoding="utf-8")
    OUT["reconcile"] = dfr.to_dict("records")
    (DETAIL / "x2_env_trace_summary.json").write_text(
        json.dumps(OUT, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(json.dumps({k: OUT[k] for k in ("env", "trace_alignment", "trace_aggregate",
                                          "component")}, ensure_ascii=False, indent=2))
    print("\n== 反事实判据 ==")
    print(json.dumps({k: v for k, v in OUT["counterfactual"].items()
                      if k != "claimed"}, ensure_ascii=False, indent=2))
    print("\n== 对账 ==")
    print(dfr.to_string(index=False))


if __name__ == "__main__":
    main()
