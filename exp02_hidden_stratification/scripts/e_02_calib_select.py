r"""EXP-02E 第 2 步：**只在 calib 上**选停止参数与判定阈值，写出 `_workpoints_frozen.json`。

本脚本从不读 val。产出
----------------------
- `outputs/e/_workpoints_frozen.json`  每个工作点的最终配置 + calib 指标 + 时间戳 + 配置表哈希
- `outputs/e/_calib_config_table.csv`  全部候选配置在 calib 上的 (mean_items, recall, spec)
                                       （供复核"为什么选这个配置"）

运行
----
    python exp02_hidden_stratification\scripts\e_02_calib_select.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import d_harness as H  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402

DECL = json.loads((C.SUB_DIRS["e"] / "_workpoints_declared.json").read_text(encoding="utf-8"))
ARMS = tuple(DECL["arms"])
TAU_GRID_BASE = tuple(DECL["stop_families"]["confidence_gate"]["grid"]["tau"])
SPEC_TARGETS_FOR_GRID = tuple(round(0.85 + 0.01 * i, 2) for i in range(15))   # 0.85..0.99
DELTA_GRID = tuple(DECL["stop_families"]["confidence_gate"]["grid"]["delta"])
KMIN_GRID = tuple(DECL["stop_families"]["confidence_gate"]["grid"]["k_min"])
KMAX_GRID = tuple(DECL["stop_families"]["confidence_gate"]["grid"]["k_max"])
FIXED_K_GRID = tuple(DECL["stop_families"]["fixed_budget"]["grid"]["K"])
RECALL_CURVE_GRID = tuple(round(0.90 + 0.01 * i, 2) for i in range(10))
K_MAX_TRACE = 90


def tau_grid_for_arm(p_trace, y) -> tuple:
    """每臂的阈值网格 = 固定 0.10:0.02:0.90 ∪ calib 上命中各特异度目标的分位阈值（revision_1）。"""
    from exp02 import evaluate as V

    taus = set(float(v) for v in TAU_GRID_BASE)
    for K in FIXED_K_GRID:
        p = np.asarray(p_trace)[:, int(K)]
        for s in SPEC_TARGETS_FOR_GRID:
            try:
                th = V.threshold_for_specificity(y, p, s)["threshold"]
            except Exception:
                continue
            taus.add(float(th))
    return tuple(sorted(taus))


def config_table(p_trace, y, tau_grid=None) -> pd.DataFrame:
    """枚举两个停止族在 calib 上的全部配置及其实测 (mean_items, recall, specificity)。"""
    rows = []
    tau_grid = TAU_GRID_BASE if tau_grid is None else tuple(tau_grid)
    for tau in tau_grid:
        for delta in DELTA_GRID:
            for k_min in KMIN_GRID:
                for k_max in KMAX_GRID:
                    if k_min > k_max:
                        continue
                    stop = H.stop_index(p_trace, tau, delta, k_min, k_max)
                    m = H.stop_metrics(p_trace, stop, tau, y)
                    rows.append({
                        "stop_family": "confidence_gate", "tau_judge": float(tau),
                        "delta": float(delta), "k_min": int(k_min), "k_max": int(k_max),
                        "fixed_k": -1, "mean_items": m["mean_items"],
                        "recall": m["recall"], "specificity": m["specificity"],
                        "median_items": m["median_items"], "p90_items": m["p90_items"],
                        "share_at_kmax": float(np.mean(stop >= k_max)),
                        "degenerate": bool(np.all((p_trace[np.arange(stop.size), stop]) < tau)),
                    })
        for K in FIXED_K_GRID:
            stop = np.full(p_trace.shape[0], int(K), dtype=np.int64)
            m = H.stop_metrics(p_trace, stop, tau, y)
            rows.append({
                "stop_family": "fixed_budget", "tau_judge": float(tau), "delta": np.nan,
                "k_min": -1, "k_max": int(K), "fixed_k": int(K), "mean_items": m["mean_items"],
                "recall": m["recall"], "specificity": m["specificity"],
                "median_items": m["median_items"], "p90_items": m["p90_items"],
                "share_at_kmax": 1.0,
                "degenerate": bool(np.all(m["_p_stop"] < tau)),
            })
    return pd.DataFrame(rows)


def select(df: pd.DataFrame, target: float, spec: float) -> tuple[dict | None, str]:
    """按预注册规则选配置；返回 (config_row | None, status)。"""
    ok = df[(df["recall"] >= target - 1e-12) & (df["specificity"] >= spec - 1e-12)]
    ok = ok[~ok["degenerate"]]
    if ok.empty:
        strict = df[(df["recall"] >= target - 1e-12) & (df["specificity"] >= spec - 1e-12)]
        return None, ("degenerate_only" if not strict.empty else "infeasible_on_calib")
    ok = ok.sort_values(["mean_items", "k_max", "k_min", "tau_judge"],
                        ascending=[True, True, True, False])
    return ok.iloc[0].to_dict(), "selected"


def main() -> int:
    C.ensure_dirs()
    ds = D.get_dataset()
    models = H.build_models(ds)
    e_tr = E.SequentialEnv(ds, "train")
    ids = e_tr.sample_ids(view="calib")
    y = ds.y[ids]
    print(f"[info] calib n={ids.size}  positive={int(y.sum())}")

    tables, traces = {}, {}
    for arm in ARMS:
        pol = H.arm_policies(models["ap"], models["ap_hard"], tau=0.5, ds=ds, include=[arm])[arm]
        t0 = time.time()
        tr = H.run_or_load(e_tr, ids, pol, K_MAX_TRACE, ap=models["ap"],
                           ap_hard=models["ap_hard"], split="calib")
        traces[arm] = tr
        tg = tau_grid_for_arm(tr["p"], y)
        tables[arm] = config_table(tr["p"], y, tau_grid=tg)
        tables[arm]["method"] = arm
        print(f"  [calib] {arm:18s} 轨迹 {K_MAX_TRACE} 步 {time.time() - t0:5.1f}s  "
              f"配置 {len(tables[arm])} 个")
    allcfg = pd.concat(tables.values(), ignore_index=True)
    # 完整配置表太大（约 8 MB），只留**审计摘要**：每个 (arm, spec 目标) 下的
    # ① 满足约束且 mean_items 最小的配置；② 满足约束时 recall 最大（可达上限）的配置
    digest = []
    for arm in ARMS:
        df = tables[arm]
        for spec in tuple(round(0.85 + 0.01 * i, 2) for i in range(15)):
            sub = df[(df["specificity"] >= spec - 1e-12) & (~df["degenerate"])]
            if sub.empty:
                continue
            a = sub.sort_values(["mean_items", "k_max", "k_min"],
                                ascending=[True, True, True]).iloc[0]
            b = sub.sort_values("recall", ascending=False).iloc[0]
            for tag, r in (("min_items_at_spec", a), ("max_recall_at_spec", b)):
                digest.append({"arm": arm, "spec_target": float(spec), "tag": tag,
                                "info_scope": "answered_k", **r.to_dict()})
    df_digest = pd.DataFrame(digest)
    digest_path = C.SUB_DIRS["e"] / "_calib_config_digest.csv"
    H.write_csv(df_digest, digest_path)
    # 三种指纹都要记：pandas 以 utf-8-sig 写出（带 BOM）、Windows 下换行是 CRLF，
    # 所以"内存里的文本哈希"与"文件字节哈希"天然不同（见 _hash_manifest.txt）。
    raw = digest_path.read_bytes()
    no_bom = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    cfg_hash = hashlib.sha256(no_bom).hexdigest()            # 与已交付 frozen 同口径
    cfg_hash_raw = hashlib.sha256(raw).hexdigest()           # sha256sum 可直接核验
    (digest_path.with_suffix(".sha256")).write_text(
        f"{cfg_hash_raw}  {digest_path.name}\n", encoding="utf-8", newline="")
    (C.SUB_DIRS["e"] / "_calib_config_table.csv").unlink(missing_ok=True)

    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "declared_at": DECL["declared_at"],
        "grid_sha256": DECL["grid_sha256"],
        "calib_config_table_sha256": cfg_hash,
        "calib_config_table_sha256_recipe": "sha256(文件字节去掉 UTF-8 BOM)；见 _hash_manifest.txt 的 no_bom 列",
        "calib_config_digest_file_sha256": cfg_hash_raw,
        "calib_n": int(ids.size),
        "calib_positives": int(y.sum()),
        "selection_rule": DECL["selection_rule"],
        "used_val": False,
        "used_test": False,
        "workpoints": {},
        "curve_cells": {},
    }
    for arm in ARMS:
        df = tables[arm]
        for target in C.RECALL_TARGETS:
            for spec in C.SPEC_CONSTRAINTS:
                cfg, status = select(df, target, spec)
                key = f"{arm}|r{target:.2f}|s{spec:.2f}"
                frozen["workpoints"][key] = {
                    "method": arm, "recall_target": float(target), "spec_target": float(spec),
                    "status": status,
                    "config": None if cfg is None else {
                        "stop_family": cfg["stop_family"], "tau_judge": float(cfg["tau_judge"]),
                        "delta": None if pd.isna(cfg["delta"]) else float(cfg["delta"]),
                        "k_min": int(cfg["k_min"]), "k_max": int(cfg["k_max"]),
                        "fixed_k": int(cfg["fixed_k"]),
                    },
                    "calib": None if cfg is None else {
                        "recall": float(cfg["recall"]), "specificity": float(cfg["specificity"]),
                        "mean_items": float(cfg["mean_items"]),
                        "median_items": float(cfg["median_items"]),
                        "p90_items": float(cfg["p90_items"]),
                        "share_at_kmax": float(cfg["share_at_kmax"]),
                        "degenerate": bool(cfg["degenerate"]),
                    },
                    # 达不到目标时，记录 calib 上的**最好可达**召回（仅作说明，不当工作点）
                    "calib_best_recall_at_constraint": (
                        float(df[df["specificity"] >= spec - 1e-12]["recall"].max())
                        if (df["specificity"] >= spec - 1e-12).any() else None),
                }
        for target in RECALL_CURVE_GRID:
            for spec in C.SPEC_CONSTRAINTS:
                cfg, status = select(df, target, spec)
                frozen["curve_cells"][f"{arm}|r{target:.2f}|s{spec:.2f}"] = {
                    "method": arm, "recall_target": float(target),
                    "spec_target": float(spec), "status": status,
                    "config": None if cfg is None else {
                        "stop_family": cfg["stop_family"], "tau_judge": float(cfg["tau_judge"]),
                        "delta": None if pd.isna(cfg["delta"]) else float(cfg["delta"]),
                        "k_min": int(cfg["k_min"]), "k_max": int(cfg["k_max"]),
                        "fixed_k": int(cfg["fixed_k"]),
                    },
                }

    out = C.SUB_DIRS["e"] / "_workpoints_frozen.json"
    payload = json.dumps(frozen, ensure_ascii=False, indent=2)
    out.write_text(payload, encoding="utf-8", newline="")
    frozen_hash = hashlib.sha256(payload.encode()).hexdigest()
    (C.SUB_DIRS["e"] / "_workpoints_frozen.sha256").write_text(
        f"{frozen_hash}  {out.name}\n", encoding="utf-8")

    n_sel = sum(1 for v in frozen["workpoints"].values() if v["status"] == "selected")
    n_inf = sum(1 for v in frozen["workpoints"].values() if v["status"] != "selected")
    print(f"[ok] {out.name}  sha256={frozen_hash[:16]}  选定 {n_sel} / 不可行 {n_inf} "
          f"（共 {len(frozen['workpoints'])} 个工作点）")
    for key, v in frozen["workpoints"].items():
        c = v["config"]
        print(f"   {key:34s} {v['status']:20s} "
              + (f"{c['stop_family']:16s} tau={c['tau_judge']:.2f} "
                 f"Δ={c['delta']} k_min={c['k_min']} k_max={c['k_max']} "
                 f"items={v['calib']['mean_items']:.1f} rec={v['calib']['recall']:.4f} "
                 f"spec={v['calib']['specificity']:.4f}" if c else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
