r"""EXP-02B 第一步：8 格交叉对照回放（固定题量 / 允许早停）+ 逐人轨迹。

规范 2.8。8 格 = 选题 {fixed_high_value, static_greedy, dynamic_greedy, historical_rl}
× {固定题量, 允许早停}。

- **固定题量**格子直接复用 EXP-02A 的 `k_max=40` 缓存（同一批受测者、同一起始状态、
  同一分类器、同一随机种子）——`a_00_run.py` 已用前缀等价自检验证"40 步轨迹的前 K 步
  = 单独跑 K 步"，所以不需要重跑。
- **允许早停**格子新跑：`stop_fn` 只看**校准后概率的风险**，与判定阈值解耦：
      stop  ⇔  risk(p_cal) < τ  且  已答题数 ≥ K_MIN(=5)
  其中 τ ∈ {0.10, 0.15, 0.25}，主分析用 τ=0.15（预声明）；判定用**跨步长统一**的
  `calib` 阈值（早停后每人的题量不同，不能用"每个 K 一个阈值"）。
- `historical_rl` 仍标 `not_comparable`（`outputs/x/historical_rl_status.json`），
  不跑、不填数。

产物
----
`outputs/cache/ab/b_*.npz`（不入库）
`outputs/_traces/b_<cell>/trajectory.jsonl`（env 的 Trajectory 格式，不入库）
`outputs/_traces/b_<cell>/per_person.jsonl`（含校准概率/风险/停止与反事实字段，不入库）
`outputs/b/b_run_manifest.json`（可入库）

运行
----
    python exp02_hidden_stratification\scripts\a_00_run.py       # 固定题量格子复用
    python exp02_hidden_stratification\scripts\b_00_run.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import ab_common as AB  # noqa: E402
from exp02 import config as C  # noqa: E402

OUT_B = C.SUB_DIRS["b"]
TAUS = (0.10, 0.15, 0.25)
PRIMARY_TAU = 0.15
K_MIN_STOP = 5
CELL_POLICIES = (C.FIXED_HIGH_VALUE, C.STATIC_GREEDY, C.DYNAMIC_GREEDY)
CLASSIFIERS = ("logit", "hgb")


def stop_fn_factory(calibrator, tau: float, k_min: int = K_MIN_STOP):
    """早停规则：校准后风险 < τ 且已答 ≥ k_min。返回 (mask, reason)。"""
    def fn(obs, p):
        pc = calibrator.transform(p) if calibrator is not None else np.asarray(p, float)
        risk = np.minimum(pc, 1.0 - pc)
        stop = (risk < tau) & (obs["n_asked"] >= k_min)
        reason = np.where(pc >= 0.5, "stop_positive", "stop_negative").astype(object)
        return stop, reason
    return fn


def build_calibration(ctx, policy: str, probe=None, tag: str = "logit"):
    """跨步长统一校准器 + 统一判定阈值（都在 calib 上定）。"""
    st_cal = ctx.strata.iloc[ctx.ids["calib"]]
    y_cal = st_cal["y"].to_numpy(int)
    cache = AB.CACHE_SUB / f"b_calib__{policy}__{tag}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        raw = z["p"]
    else:
        run, _ = AB.run_cell(ctx, "calib", policy, k_max=AB.K_MAX, probe=probe,
                             meta={"tag": f"calib::{tag}"})
        raw = run.p
        np.savez_compressed(C.assert_private_path(cache), p=raw, y=y_cal)
    cal = AB.fit_platt_global(y_cal, raw)
    pc = AB.apply_platt(cal, raw)
    pooled = pc[:, 1:].ravel()
    yb = np.repeat(y_cal, pc.shape[1] - 1)
    ok = np.isfinite(pooled)
    thr = {spec: float(AB.threshold_spec(yb[ok], pooled[ok], spec)["threshold"])
           for spec in (AB.PRIMARY_SPEC, AB.SECONDARY_SPEC)}
    return cal, thr, raw


def cell_tag(policy: str, mode: str, tau: float | None = None, clf: str = "logit") -> str:
    if mode == "fixed":
        return AB.run_tag(policy, "val", C.SPLIT_SEED, AB.K_MAX, f"clf-{clf}")
    return AB.run_tag(policy, "val", C.SPLIT_SEED, AB.K_MAX, f"stop{tau}__clf-{clf}")


def run_stop_cell(ctx, policy: str, tau: float, cal, probe=None, clf: str = "logit"):
    fn = stop_fn_factory(cal, tau)
    run, res = AB.run_cell(ctx, "val", policy, k_max=AB.K_MAX, probe=probe,
                           stop_fn=fn, meta={"tau": tau, "clf": clf, "tag": f"stop{tau}"})
    return run, res


def write_cell_traces(ctx, policy: str, run, res, cal, thr, tau, clf: str):
    """逐人轨迹（不入库）。env 的 Trajectory 格式 + 含校准概率/风险的精简版。"""
    e = AB.E.SequentialEnv(ctx.ds, "val")
    run_name = f"b_{policy}__{'fixed' if tau is None else f'stop{tau}'}__{clf}"
    p_raw = run.p
    p_cal = AB.apply_platt(cal, p_raw)
    rows = np.arange(run.n)
    k = run.stop_step.astype(int)
    pc_stop = p_cal[rows, k]
    dec_thr = thr[AB.PRIMARY_SPEC]
    pred = (pc_stop >= dec_thr).astype(int)
    post = {
        "y": ctx.strata.iloc[run.ids]["y"].to_numpy(int),
        "group": ctx.strata.iloc[run.ids]["group"].to_numpy(),
        "total": ctx.strata.iloc[run.ids]["total"].to_numpy(int),
        "pst": ctx.strata.iloc[run.ids]["pst"].to_numpy(int),
        "flip_bin": ctx.strata.iloc[run.ids]["flip_bin"].to_numpy(),
        "flip_distance": ctx.strata.iloc[run.ids]["flip_distance"].to_numpy(float),
        "hash": np.asarray(ctx.ds.pattern_hash[run.ids], dtype=object),
    }
    records = []
    for i in range(run.n):
        kk = int(k[i])
        records.append({
            "uid": hashlib.sha256(f"{post['hash'][i]}|{run.ids[i]}".encode()).hexdigest()[:12],
            "row": int(run.ids[i]),
            "cell": run_name,
            "policy": policy,
            "classifier": clf,
            "stop_tau": tau,
            "k_max": int(run.k_max),
            "decision_threshold_calib": float(dec_thr),
            "items": [int(v) for v in run.items[i, :kk]],
            "answers": [int(v) for v in run.answers[i, :kk]],
            "p_cal_trace": [float(v) for v in p_cal[i, : kk + 1]],
            "risk_trace": [float(min(v, 1.0 - v)) for v in p_cal[i, : kk + 1]],
            "p_raw_trace": [float(v) for v in p_raw[i, : kk + 1]],
            "stop_step": kk,
            "stop_reason": str(run.stop_reason[i]),
            "n_asked_total": int(run.n_asked[i]),
            "pred": int(pred[i]),
            "p_final_cal": float(pc_stop[i]),
            "y_true": int(post["y"][i]),
            "group_true": str(post["group"][i]),
            "total_true": int(post["total"][i]),
            "pst_true": int(post["pst"][i]),
            "flip_bin": str(post["flip_bin"][i]),
            "flip_distance": float(post["flip_distance"][i]),
            "missed": bool(post["y"][i] == 1 and pred[i] == 0),
            "false_alarm": bool(post["y"][i] == 0 and pred[i] == 1),
            "pattern_hash": str(post["hash"][i]),
        })
    AB.write_private_jsonl(records, C.TRACE_DIR / run_name / "per_person.jsonl")
    AB.E.write_traces(e, res, run=run_name, strategy=policy, append=False,
                      meta={"tau": tau, "clf": clf,
                            "decision_threshold": float(dec_thr)})
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-02B 8 格交叉对照回放")
    ap.add_argument("--skip-hgb", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ctx = AB.build_ctx(with_hgb=not args.skip_hgb, n_draws=2)
    OUT_B.mkdir(parents=True, exist_ok=True)
    manifest = []

    # ---- 分类器：主 logit（probe）+ 备选 hgb（只用于"只换分类器"）
    probes = {"logit": None}                      # None = 用 ctx.pr
    if ctx.hgb is not None:
        probes["hgb"] = AB.HGBAdapter(ctx.hgb)

    for clf, probe in probes.items():
        for policy in CELL_POLICIES:
            cal, thr, _ = build_calibration(ctx, policy, probe=probe, tag=clf)
            for tau in TAUS:
                tt = time.time()
                run, res = run_stop_cell(ctx, policy, tau, cal, probe=probe, clf=clf)
                path = AB.save_run(run, cell_tag(policy, "stop", tau, clf))
                recs = write_cell_traces(ctx, policy, run, res, cal, thr, tau, clf)
                stopped = int((run.stop_step < AB.K_MAX).sum())
                manifest.append({
                    "cell": f"{policy}__stop{tau}__{clf}",
                    "policy": policy, "mode": "early_stop", "tau": tau, "classifier": clf,
                    "K": None, "n": int(run.n), "stopped_early": stopped,
                    "mean_stop_step": float(run.stop_step.mean()),
                    "decision_threshold_calib": float(thr[AB.PRIMARY_SPEC]),
                    "seconds": round(time.time() - tt, 1), "cache": path.name,
                    "traces": len(recs),
                })
                print(f"[stop] {clf:5s} {policy:17s} tau={tau} 早停 {stopped}/{run.n} "
                      f"平均 {run.stop_step.mean():.1f} 题  {time.time() - tt:.1f}s")

    # ---- 固定题量格子：复用 EXP-02A 缓存（同一批人 / 同一起始状态 / 同一分类器）
    for clf, probe in probes.items():
        for policy in CELL_POLICIES:
            if clf == "logit":
                tag = AB.run_tag(policy, "val", C.SPLIT_SEED, AB.K_MAX)
                try:
                    run = AB.load_run(tag)
                    src = "exp02a_cache"
                except FileNotFoundError:
                    run, _ = AB.run_cell(ctx, "val", policy, k_max=AB.K_MAX)
                    src = "rerun"
                cal, thr, _ = build_calibration(ctx, policy, probe=None, tag="logit")
                for k in (10, 20, 40):
                    p_cal = AB.apply_platt(cal, run.p)
                    pred = (p_cal[:, k] >= thr[AB.PRIMARY_SPEC]).astype(int)
                    yv = ctx.strata.iloc[run.ids]["y"].to_numpy(int)
                    manifest.append({
                        "cell": f"{policy}__fixed{k}__logit", "policy": policy,
                        "mode": "fixed", "tau": None, "classifier": "logit", "K": int(k),
                        "n": int(run.n), "stopped_early": 0, "mean_stop_step": float(k),
                        "decision_threshold_calib": float(thr[AB.PRIMARY_SPEC]),
                        "source": src,
                        "misses": int(((yv == 1) & (pred == 0)).sum()),
                        "recall": float(pred[yv == 1].mean()),
                        "specificity": float(1 - pred[yv == 0].mean()),
                    })
            else:
                run, _ = AB.run_cell(ctx, "val", policy, k_max=AB.K_MAX, probe=probe,
                                     meta={"tag": "fixed_hgb"})
                AB.save_run(run, cell_tag(policy, "fixed", None, clf))
                cal, thr, _ = build_calibration(ctx, policy, probe=probe, tag="hgb")
                manifest.append({
                    "cell": f"{policy}__fixed20__{clf}", "policy": policy,
                    "mode": "fixed", "tau": None, "classifier": clf, "K": 20,
                    "n": int(run.n), "stopped_early": 0, "mean_stop_step": 20.0,
                    "decision_threshold_calib": float(thr[AB.PRIMARY_SPEC]),
                })
    # historical_rl：不可比较
    manifest.append({**AB.P.not_comparable_row({
        "cell": "historical_rl__fixed", "mode": "fixed"}), "K": 20})
    manifest.append({**AB.P.not_comparable_row({
        "cell": "historical_rl__stop", "mode": "early_stop"}), "tau": PRIMARY_TAU})

    AB.write_json({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "spec": "RESEARCH_SPEC_ROUND2 §2.8（8 格交叉对照）",
        "design": {
            "policies": list(CELL_POLICIES) + [C.HISTORICAL_RL],
            "modes": ["fixed", "early_stop"],
            "taus": list(TAUS), "primary_tau": PRIMARY_TAU, "k_min_stop": K_MIN_STOP,
            "fixed_budgets": [10, 20, 40], "primary_fixed_K": 20,
            "classifier_swap": list(probes),
            "note": "停止规则只看校准后风险，与判定阈值解耦；判定阈值在 calib 上跨步长统一",
        },
        "historical_rl": AB.P.historical_rl_status(),
        "cells": manifest,
        "seconds": round(time.time() - t0, 1),
    }, OUT_B / "b_run_manifest.json")
    print(f"\n完成 {len(manifest)} 格：{time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
