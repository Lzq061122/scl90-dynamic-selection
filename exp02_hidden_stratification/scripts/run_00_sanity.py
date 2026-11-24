r"""EXP-02 环境自检：数据 / 环境协议 / 策略 / 探针 / 评价 / 隐私闸。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\run_00_sanity.py

任何一项不通过都以非零码退出；后续子实验不得在失败的基础上继续。

**负控**（本脚本的关键部分，不能是恒真检验）
-------------------------------------------
1. `mask`：把未答位置的分数换成垃圾值后，编码必须完全不变。故意写坏的
   `leaky_encoder_using_raw_scores` 必须被抓到。
2. `full_total`：把**完整答卷**的 total/pst/max_factor_mean 注入特征，
   `assert_no_feature_leak` 必须**真的抛错**。
3. `oracle_label`：注入 y 本身，必须抛错。
4. 反恒真：干净特征必须**不**触发报警；且负控失败时脚本明确判 FAIL。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402
from exp02 import viz  # noqa: E402


def check(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _json_safe(obj):
    """把 numpy 标量 / NaN 转换成本地可 JSON 化的类型。"""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, float):
        return obj if obj == obj else None
    return obj


def main() -> int:
    C.ensure_dirs()
    checks: list[dict] = []
    notes: dict = {}

    # ------------------------------------------------------------------ 数据
    ds = D.get_dataset()
    av = D.availability_report()
    notes["availability"] = av
    checks += [
        check("数据行数 == 14371", len(ds) == C.EXPECTED_ROWS, str(len(ds))),
        check("90 题", ds.X.shape[1] == C.N_ITEMS, str(ds.X.shape)),
        check("SHA256 与冻结记录一致", bool(ds.sha256_ok)),
        check("取值域 0..4", [int(ds.X.min()), int(ds.X.max())] == [0, 4]),
        check("group>0 ⇔ R0 阳性", bool(np.array_equal((ds.group_code > 0).astype(np.int8), ds.y))),
        check("划分计数合计 == n", sum(av["split_counts"].values()) == len(ds),
              str(av["split_counts"])),
        check("fit/calib/val/test 均非空", all(av["views"][k] > 0 for k in ("fit", "calib", "val", "test")),
              str(av["views"])),
    ]

    # G1/G4 观测为 0 是**经验分布**结果，不是规则禁止（规范 0.5 第一条）
    checks.append(
        check("G1/G4 观测为 0（经验稀有，非规则禁止）",
              av["group_counts"]["G1"] == 0 and av["group_counts"]["G4"] == 0,
              str(av["group_counts"]))
    )

    # fit / calib 不得共享同一份作答模式
    view = D.calib_view(ds)
    h_fit = set(ds.pattern_hash[view == "fit"])
    h_cal = set(ds.pattern_hash[view == "calib"])
    checks.append(check("fit 与 calib 的 pattern_hash 无交集", not (h_fit & h_cal),
                        f"fit={len(h_fit)} calib={len(h_cal)} overlap={len(h_fit & h_cal)}"))

    flip = av["flip_distance"]
    notes["flip_distance"] = flip
    if flip["status"] == C.OK:
        fd = D.get_flip_distance(ds)
        checks.append(check("flip_distance 覆盖完整且非负", bool(np.isfinite(fd).all() and (fd >= 0).all())))
    else:
        fd = D.get_flip_distance(ds)
        checks.append(check("flip_distance 已降级为 NaN（接口在位，不静默当 0）",
                            bool(np.isnan(fd).all()), str(flip.get("reason"))[:120]))

    # 分层
    strata = D.build_strata(ds)
    hard = D.hard_positive_mask(ds, "primary", strata)
    near = D.hard_positive_mask(ds, "near_boundary", strata)
    checks += [
        check("分层表行数与数据一致", len(strata) == len(ds)),
        check("hard_positive ⊆ {G3,G5,G6,G7} 阳性",
              bool(np.all(np.isin(ds.group_name[hard], C.HARD_POSITIVE_GROUPS))) and
              bool(np.all(ds.y[hard] == 1)), f"n={int(hard.sum())}"),
        check("hard_near_boundary ⊆ hard_positive", bool(np.all(near <= hard)),
              f"n={int(near.sum())}"),
        check("severity_quintile ∈ 1..5", bool(set(np.unique(strata['severity_quintile'])) <= {1, 2, 3, 4, 5})),
    ]
    notes["strata_preview"] = D.strata_summary(ds, strata).head(8).to_dict("records")

    # --------------------------------------------------------------- 环境协议
    e = E.SequentialEnv(ds, C.REPORT_SPLIT)
    ids = e.sample_ids(6, seed=7)
    st = e.reset(ids)
    obs0 = e.observe(st)
    checks += [
        check("observe 只暴露 4 类字段（无真值/无标签）",
              tuple(sorted(k for k in obs0 if k != "Z")) ==
              ("answered", "n_asked", "order", "scores")),
        check("初始状态全部未答（scores 全 NaN）", bool(np.isnan(obs0["scores"]).all())),
        check("初始状态无已答标记", not bool(obs0["answered"].any())),
    ]

    # 第 1 步：每行问不同的题（验证逐人题号语义）；第 2 步：整批问同一题
    order = np.array([1, 2, 3, 4, 5, 6])
    scores, st = e.step(st, order)
    truth = ds.X[ids, order - 1].astype(float)
    checks += [
        check("step 返回真实作答（逐行不同题号）", bool(np.array_equal(scores, truth))),
        check("state 累积题号顺序", bool(np.array_equal(st.order[:, 0], order))),
        check("n_asked 正确累加", bool(np.all(st.n_asked == 1))),
    ]

    st = e.step(st, np.full(6, 11))[1]
    obs1 = e.observe(st)
    per_row_ok = all(
        float(obs1["scores"][i, order[i] - 1]) == float(ds.X[ids[i], order[i] - 1])
        and float(obs1["scores"][i, 10]) == float(ds.X[ids[i], 10])
        for i in range(6)
    )
    checks += [
        check("已答位置写回分数", per_row_ok),
        check("每行已答 2 题", bool(np.all(obs1["answered"].sum(axis=1) == 2)) and
              bool(np.all(obs1["n_asked"] == 2))),
        check("未答位置仍为 NaN（计数一致）",
              int(np.isnan(obs1["scores"]).sum()) == 6 * C.N_ITEMS - int(obs1["answered"].sum()),
              f"nan={int(np.isnan(obs1['scores']).sum())}"),
    ]

    # 未答 NaN vs 已答 0 分：找一个真的答过 0 的受测者
    zero_rows = np.where(ds.X[ids] == 0)
    if zero_rows[0].size:
        i0, j0 = int(zero_rows[0][0]), int(zero_rows[1][0])
        st3 = e.reset(ids)
        got, st3 = e.step(st3, np.full(6, j0 + 1))
        other = (j0 + 1) % C.N_ITEMS
        checks.append(
            check("已答 0 分 != 未答 NaN",
                  bool(got[i0] == 0.0) and float(st3.scores[i0, j0]) == 0.0
                  and np.isnan(st3.scores[i0, other]),
                  f"row={i0} item={j0 + 1}")
        )
    else:
        checks.append(check("已答 0 分 != 未答 NaN", False, "样本里找不到 0 分作答（异常）"))

    # 协议违规必须报错
    def raises(fn) -> bool:
        try:
            fn()
        except Exception:
            return True
        return False

    checks += [
        check("重复提问必须报错", raises(lambda: e.step(st, np.full(6, order[0])))),
        check("题号越界必须报错", raises(lambda: e.step(st, np.full(6, 91)))),
        check("题号 0 必须报错", raises(lambda: e.step(st, np.full(6, 0)))),
        check("空批次必须报错", raises(lambda: e.reset(np.array([], dtype=int)))),
    ]

    post = e.post_hoc(st)
    checks.append(
        check("post_hoc 与数据一致",
              bool(np.array_equal(post["y"], ds.y[ids])) and
              bool(np.array_equal(post["total"], ds.total[ids])))
    )

    # ---------------------------------------------------------------- 探针
    # 泄漏审计用一批 400 人的状态：6 行 540 列的 one-hot 会天然出现"巧合完美分离"，
    # 那不是泄漏证据（probe.detect_feature_leak 也内置了 n>=50 的门槛）。
    ids_audit = e.sample_ids(400, seed=11)
    st_audit = e.reset(ids_audit)
    for j in (1, 2, 3, 4):
        st_audit = e.step(st_audit, np.full(ids_audit.size, j))[1]
    obs_audit = e.observe(st_audit)
    y_audit = ds.y[ids_audit]

    fit_ids = np.where(ds.split == "train")[0][:3000]
    pr = Q.MaskedProbe.fit(ds, fit_ids, seed=C.SPLIT_SEED, n_draws=1, C_reg=0.5)
    feats_clean = Q.encode_obs(obs_audit)
    checks += [
        check("编码维度 90×6", feats_clean.shape == (400, C.N_ITEMS * Q.N_CODES),
              str(feats_clean.shape)),
        check("干净特征不触发泄漏报警（反恒真）",
              not Q.detect_feature_leak(feats_clean, ds=ds, rows=ids_audit, y=y_audit)),
    ]

    # 掩码一致性：干净编码必须过；故意写坏的编码必须被抓
    audit = Q.audit_mask_consistency(Q.encode_obs, obs_audit, seed=0)
    checks.append(check("干净编码通过掩码一致性审计", audit["passed"],
                        f"max|Δ|={audit['max_abs_diff']:.3g}"))
    checks.append(
        check("负控：把未答当 0 的编码器必须被抓",
              raises(lambda: Q.audit_mask_consistency(
                  Q.leaky_encoder_using_raw_scores, obs_audit, seed=0)))
    )

    # 负控：把完整总分注入特征 → 必须真的抛错
    X_full = ds.X[ids_audit]
    neg: dict = {}

    def _try_leak(kind: str) -> dict:
        try:
            f = Q.encode_obs(obs_audit, inject=kind, truth=X_full, y=y_audit)
            Q.assert_no_feature_leak(f, ds=ds, rows=ids_audit, y=y_audit)
            return {"raised": False, "message": ""}
        except Q.LeakageError as exc:
            return {"raised": True, "message": str(exc)[:160]}

    neg["full_total"] = _try_leak("full_total")
    neg["oracle_label"] = _try_leak("oracle_label")
    checks += [
        check("负控：注入完整总分（total/pst/max_factor_mean）必须报错",
              neg["full_total"]["raised"], neg["full_total"]["message"]),
        check("负控：注入真实标签必须报错",
              neg["oracle_label"]["raised"], neg["oracle_label"]["message"]),
    ]

    p_val = pr.predict_obs(obs1)
    checks.append(check("探针可预测且概率合法", bool(np.all((p_val >= 0) & (p_val <= 1))) and p_val.size == 6,
                        f"p={np.round(p_val, 3).tolist()}"))

    # 校准：小样本上拟合一次，只验证接口与单调性
    cal_ids = np.where(D.calib_view(ds) == "calib")[0][:800]
    e_cal = E.SequentialEnv(ds, "train")
    st_cal = e_cal.reset(cal_ids)
    for j in range(1, 6):
        st_cal = e_cal.step(st_cal, np.full(cal_ids.size, j))[1]
    p_cal = pr.predict_obs(e_cal.observe(st_cal))
    cal = Q.PlattCalibrator().fit(p_cal, ds.y[cal_ids])
    p_adj = cal.transform(p_cal)
    diag = Q.calibration_report(p_adj, ds.y[cal_ids], prefix="cal_")
    checks += [
        check("Platt 校准可拟合且输出合法", bool(np.all((p_adj >= 0) & (p_adj <= 1)))),
        check("概率指标可计算（Brier/LogLoss/ECE 均有限）",
              all(np.isfinite(diag[k]) for k in ("cal_brier", "cal_log_loss", "cal_ece"))),
    ]
    notes["calibration"] = {k: round(v, 6) for k, v in diag.items()}

    # ---------------------------------------------------------------- 策略
    pol_orig = P.OriginalOrderPolicy()
    pol_hv = P.FixedHighValuePolicy.build(ds)
    pol_rule = P.RuleAwareRefPolicy()
    pol_rand = P.RandomPolicy(seed=C.SPLIT_SEED)

    def _is_perm(a) -> bool:
        a = np.asarray(a)
        return a.size == C.N_ITEMS and np.unique(a).size == C.N_ITEMS and a.min() == 1 and a.max() == C.N_ITEMS

    checks += [
        check("original_order 是 1..90 排列", _is_perm(pol_orig.order())),
        check("fixed_high_value 是排列且只用 train 生成",
              _is_perm(pol_hv.order()) and pol_hv.provenance.get("built_from") == "train"),
        check("fixed_high_value 的 provenance 记录了 train 行数",
              pol_hv.provenance.get("n_train") == int((ds.split == "train").sum()),
              str(pol_hv.provenance.get("n_train"))),
        check("fixed_high_value 拒绝用 val 生成",
              raises(lambda: P.FixedHighValuePolicy.build(ds, split="val"))),
        check("rule_aware_ref 是排列且标为 rule_informed",
              _is_perm(pol_rule.order()) and pol_rule.route == "rule_informed"),
        check("random 同 seed 可复现",
              bool(np.array_equal(_rand_perm(1, 4), _rand_perm(1, 4)))),
    ]

    rl = P.historical_rl_status()
    notes["historical_rl"] = rl
    checks.append(check("historical_rl 标为 not_comparable 且写了原因",
                        rl["status"] == C.NOT_COMPARABLE and len(rl["evidence"]) >= 3))
    checks.append(check("historical_rl 不可构造（不得用未验证数字填表）",
                        raises(lambda: P.build(C.HISTORICAL_RL))))

    # ---------------------------------------------------------------- 回放
    res = E.run_batch(e, ids, pol_orig, k_max=3, probe=pr)
    checks += [
        check("run_batch 记录了 3 步题号/答案",
              res.items.shape == (6, 3) and bool(np.array_equal(res.items[:, 0], np.full(6, 1)))),
        check("run_batch 的答案与真实答卷一致",
              bool(np.array_equal(res.answers.astype(int), ds.X[ids][np.arange(6)[:, None],
                                                                    res.items.astype(int) - 1]))),
        check("run_batch 概率轨迹形状正确", res.p.shape == (6, 4)),
    ]

    # 早停：2 题后停止，记录必须按 stop_step 切
    def stop2(obs, p):
        return obs["n_asked"] >= 2, np.array(["early_negative"] * len(obs["n_asked"]), dtype=object)

    res2 = E.run_batch(e, ids, pol_orig, k_max=5, probe=pr, stop_fn=stop2)
    rec0 = res2.record(0)
    checks += [
        check("早停生效（stop_step==2）", bool(np.all(res2.stop_step == 2)), str(res2.stop_step.tolist())),
        check("早停后记录按 stop_step 切", len(rec0["items"]) == 2 and len(rec0["p_trace"]) == 3),
        check("早停原因被记录", rec0["stop_reason"] == "early_negative"),
    ]

    # 轨迹落盘 + 隐私闸
    tpath = E.write_traces(e, res, run="sanity", strategy=C.ORIGINAL_ORDER, append=False)
    back = E.read_traces(tpath)
    checks += [
        check("轨迹落盘可回读（6 条）", len(back) == 6, str(tpath)),
        check("轨迹只出现在 _traces 下",
              str(tpath).startswith(str(C.TRACE_DIR))),
        check("轨迹不含 record_id、不含 90 题全量作答",
              all(("record_id" not in r) and (len(r["answers"]) == r["stop_step"])
                  for r in back)),
        check("隐私闸拒绝写进会提交的路径",
              raises(lambda: E.write_traces(e, res, run="bad", strategy="x",
                                            path=C.SUB_DIRS["a"] / "trace.jsonl"))),
    ]
    ignored = _git_ignored(tpath)
    notes["git_ignore_check"] = ignored
    checks.append(check("git 已忽略 _traces（gitignore 生效）",
                        ignored["status"] in ("ignored", "skipped"),
                        f"{ignored['status']}: {ignored.get('detail', '')}"))

    # ---------------------------------------------------------------- 评价
    yy = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    pp = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    bm = V.binary_metrics(yy, pred=pp)
    checks += [
        check("混淆矩阵计数正确",
              (bm["tp"], bm["fn"], bm["fp"]) == (1, 2, 1), str(bm["tp"] + bm["fn"] + bm["fp"])),
        check("recall/specificity 正确",
              abs(bm["recall"] - 1 / 3) < 1e-12 and abs(bm["specificity"] - 4 / 5) < 1e-12),
    ]

    rng = np.random.default_rng(0)
    ys = rng.integers(0, 2, 400)
    ss = np.clip(0.4 * ys + rng.normal(0.5, 0.2, 400), 0, 1)
    thr = V.threshold_for_specificity(ys, ss, 0.90)
    got = V.metrics_at_specificity(ys, ss, 0.90, threshold=thr["threshold"])
    checks += [
        check("固定特异度阈值可达标", thr["feasible"] and got["specificity"] >= 0.90 - 1e-12,
              f"spec={got['specificity']:.3f}"),
        check("同特异度对照表可生成",
              len(V.matched_specificity_compare(ys, {"a": ss}, ys, {"a": ss}, 0.90)) == 1),
    ]

    cl = rng.integers(0, 40, 400)
    cbm = V.cluster_bootstrap_metric(cl, ys, (ss >= 0.5).astype(int), reps=60, seed=1)
    cbp = V.cluster_bootstrap_paired(cl, ys, (ss >= 0.5).astype(int), (ss >= 0.6).astype(int),
                                     reps=60, seed=1)
    checks += [
        check("聚类 bootstrap CI 可用（按 pattern_hash 重抽样）",
              np.isfinite([cbm["point"], cbm["lo"], cbm["hi"]]).all() and cbm["n_clusters"] == 40),
        check("配对 bootstrap 给出 CI + McNemar p（不再有 p_two_sided）",
              np.isfinite([cbp["point"], cbp["lo"], cbp["hi"],
                           cbp["p_mcnemar"], cbp["p_boot_descriptive"]]).all()
              and "p_two_sided" not in cbp,
              f"p_mcnemar={cbp['p_mcnemar']:.4g} p_boot={cbp['p_boot_descriptive']:.4g}"),
        # r-seq C10b：长度不一致必须报错
        check("聚类 bootstrap 长度不一致必须报错（C10b）",
              raises(lambda: V.cluster_bootstrap_metric(cl[:20], ys, (ss >= 0.5).astype(int)))),
        check("配对 bootstrap 长度不一致必须报错（C10b）",
              raises(lambda: V.cluster_bootstrap_paired(cl, ys, (ss >= 0.5).astype(int)[:100],
                                                        (ss >= 0.6).astype(int)))),
        check("McNemar 长度不一致必须报错（C10b）",
              raises(lambda: V.mcnemar_exact(ys, ys[:100], ys))),
    ]

    # r-seq C3c：门槛不得静默失效
    no_pos = pd.DataFrame({"group": ["G3", "G5", "G6"], "N": [500, 400, 20],
                           "recall": [0.60, 0.55, 0.10]})
    checks += [
        check("worst_group_recall 缺 positives 列必须报错（C3c）",
              raises(lambda: V.worst_group_recall(no_pos))),
        check("worst_group_recall 显式 min_n=None 才允许跳过门槛（C3c）",
              V.worst_group_recall(no_pos, min_n=None)["gate_applied"] is False),
    ]

    # r-seq C4d：degenerate 与 feasible 一致、不再丢掉"全判阴"这个唯一可行点
    y_deg = np.array([1, 1, 0, 0, 0, 0])
    s_deg = np.array([0.1, 0.2, 0.9, 0.8, 0.95, 0.99])       # 阳性分数最低
    deg = V.threshold_for_specificity(y_deg, s_deg, 0.99)
    checks += [
        check("threshold_for_specificity 不可达时标 degenerate 且 feasible 与真实特异度一致（C4d）",
              deg["feasible"] is True and deg["degenerate"] is True
              and deg["specificity"] >= 0.99 - 1e-12 and deg["recall"] == 0.0,
              f"thr={deg['threshold']:.4g} spec={deg['specificity']:.3f}"),
        check("metrics_at_specificity 自选阈值时必须告警并登记（C4f）",
              _warns(lambda: V.metrics_at_specificity(y_deg, s_deg, 0.90))),
    ]

    # r-seq C10a：info_scope 必须显式，full90 不得冒充可部署
    ms_default = V.binary_metrics(yy, pred=pp, info_scope=V.INFO_SCOPE_ANSWERED_K)
    ms_full = V.binary_metrics(yy, pred=pp, info_scope=V.INFO_SCOPE_FULL90)
    gm_scope = V.group_metrics(ys, (ss >= 0.5).astype(int),
                               np.where(ys == 1, "G3", "G0"), info_scope=V.INFO_SCOPE_FULL90)
    mixed = pd.concat([pd.DataFrame([ms_default]), pd.DataFrame([ms_full])], ignore_index=True)
    checks += [
        check("binary_metrics 带 info_scope 且缺省为 answered_k（C10a）",
              ms_default["info_scope"] == V.INFO_SCOPE_ANSWERED_K
              and ms_default["usable_for_deployment"] is True),
        check("full90 标记为不可部署并带告警文案（C10a）",
              ms_full["usable_for_deployment"] is False and bool(ms_full["info_scope_warning"])),
        check("group_metrics 同样携带 info_scope（C10a）",
              set(gm_scope["info_scope"]) == {V.INFO_SCOPE_FULL90}),
        check("混 scope 的汇总表必须报错 / 可拆分（C10a）",
              raises(lambda: V.require_scope_column(mixed))
              and set(V.split_by_scope(mixed)) == {V.INFO_SCOPE_ANSWERED_K, V.INFO_SCOPE_FULL90}),
        check("门槛口径分列：gate_recall 按阳性数、gate_records 按记录数（C9d）",
              V.binary_metrics(np.array([1] * 10 + [0] * 490),
                               pred=np.array([1] * 5 + [0] * 495))["gate_records"] == "infer"
              and V.binary_metrics(np.array([1] * 10 + [0] * 490),
                                   pred=np.array([1] * 5 + [0] * 495))["gate_recall"] == "count_only"),
        check("裸 gate 字段已移除（误用即 KeyError，见 D12）",
              "gate" not in V.binary_metrics(yy, pred=pp)
              and "gate" not in gm_scope.columns
              and "gate" not in V.effective_n(ys, np.where(ys == 1, "G3", "G0"),
                                              np.arange(ys.size)).columns),
        check("cluster_bootstrap_* 结果带 info_scope（C10a）",
              cbm["info_scope"] == V.INFO_SCOPE_ANSWERED_K
              and cbp["info_scope"] == V.INFO_SCOPE_ANSWERED_K),
    ]

    mc = V.mcnemar_exact(np.array([1, 1, 1, 0, 0]), np.array([1, 1, 0, 0, 0]), np.array([1, 0, 0, 0, 1]))
    checks += [
        check("McNemar 精确检验计数正确", (mc["b"], mc["c"]) == (2, 0), str(mc)),
        check("BH-FDR 单调不减",
              bool(np.all(np.diff(V.bh_fdr(np.array([0.01, 0.02, 0.5, np.nan])[[0, 1, 2]])) >= -1e-12))),
        check("δ 等效性三态可判定",
              V.delta_equivalence(0.0, -0.01, 0.01, 0.02) == "equivalent" and
              V.delta_equivalence(0.05, 0.03, 0.07, 0.02) == "superior" and
              V.delta_equivalence(0.01, -0.05, 0.07, 0.02) == "inconclusive"),
    ]

    # ---------------------------------------------------------------- 汇总
    font = viz.setup_style()
    notes["font"] = font

    failed = [c for c in checks if not c["ok"]]
    report = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "checks_total": len(checks),
        "checks_failed": len(failed),
        "negative_controls": neg,
        "checks": checks,
        "notes": notes,
    }
    out = C.SUB_DIRS["x"] / "sanity_report.json"
    out.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    (C.SUB_DIRS["x"] / "historical_rl_status.json").write_text(
        json.dumps(rl, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps({"views": av["views"], "groups": av["group_counts"],
                      "flip_distance": flip}, ensure_ascii=False, indent=2))
    print("\n--- 自检 ---")
    for c in checks:
        mark = "OK  " if c["ok"] else "FAIL"
        print(f"[{mark}] {c['name']}" + (f"  | {c['detail']}" if c["detail"] else ""))
    print(f"\n通过 {len(checks) - len(failed)}/{len(checks)}；写入 {out}")
    return 0 if not failed else 1


def _rand_perm(seed: int, n: int) -> np.ndarray:
    r = P.RandomPolicy(seed=seed)
    r.reset(n)
    return r._perm.copy()


def _warns(fn) -> bool:
    """调用 fn 并检查是否发出 UserWarning（用于 C4f 的 in-sample 告警）。"""
    import warnings as _w

    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        try:
            fn()
        except Exception:
            return False
    return any(issubclass(w.category, UserWarning) for w in rec)


def _git_ignored(path: Path) -> dict:
    """用 git check-ignore 验证隐私排除真的生效（git 不可用则记 skipped）。"""
    try:
        cp = subprocess.run(
            ["git", "check-ignore", "-q", str(path)],
            cwd=str(REPO_ROOT), capture_output=True, timeout=20,
        )
    except Exception as exc:                       # git 缺失 / 非仓库
        return {"status": "skipped", "detail": str(exc)[:120]}
    if cp.returncode == 0:
        return {"status": "ignored", "detail": str(path)}
    if cp.returncode == 1:
        return {"status": "not_ignored", "detail": str(path)}
    return {"status": "skipped", "detail": cp.stderr.decode(errors="ignore")[:120]}


if __name__ == "__main__":
    raise SystemExit(main())
