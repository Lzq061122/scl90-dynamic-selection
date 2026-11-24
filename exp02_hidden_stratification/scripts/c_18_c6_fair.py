r"""EXP-02C 关键对照 #6 的公平版：风险信号 vs 严重度信号（同人数、同深度、同选题机制）。

为什么需要这一步
----------------
r-audit 的对抗性复核指出：我在 t6 的表述把"打平的那一对"说错了——
逐位相等的是 **`risk_aware_review`（全员、深度 L） vs `severity_gated_review`（高严重度子集、深度 L）**，
不是 `selective_review` vs `severity_gated_review`。这条更正已在 `outputs/c/SUMMARY.md` 与
`outputs/c/deviations.md`（D-RC）中改写。

但两个参加的"全员 vs 子集"比较**题量不相等**（fixed：1416 vs 639 人，2.2 倍；dynamic：1323 vs 319 人，4.1 倍），
不能用来主张"风险信号有独立增量"。本脚本做**预算公平**的版本：

- `q` 门槛：**在每个基线自己的 calib 复核池**上取 `q` 的中位数 → 覆盖 50%（不看召回）；
- `严重度` 门槛：按**已答均分**取同样人数（严格同人数）；
- 两个臂**同一选题机制**（困难加权贪心）、**同一深度 L**、**同一最终判定分类器与阈值**。
→ 唯一的差别就是"挑谁"用的信号：困难加权概率 `q` vs 已答均分 `severity`。

产出
----
`outputs/c/c_confound_c6_pairs.csv`：逐（基线 × 预算 × 比较对）的挽回/覆盖人数/题量/McNemar/半区重叠

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification/scripts/c_18_c6_fair.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import probe as Q  # noqa: E402

BUDGETS = tuple(C.BUDGETS_L)
LMAX = max(BUDGETS)


def calib_gate_own(ds, env_cal: E.SequentialEnv, baseline: str, base_probe, hard_probe) -> tuple[float, int]:
    """在**该基线自己**的 calib 复核池上取 q 的中位数（覆盖 50%），不看任何召回。"""
    cal_ids = env_cal.sample_ids(None, view="calib", seed=C.SPLIT_SEED)
    cal_pool, _ = L.build_pool(ds, env_cal, cal_ids, baseline, base_probe)
    q = hard_probe.predict_obs(env_cal.observe(cal_pool.state))
    return float(np.median(q)), cal_pool.n


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    base_probe = L.build_base_probe(ds)
    hard_probe = L.build_hard_probe(ds, strata)
    out_dir = C.sub_dir("c")
    rows: list[dict] = []

    for baseline in L.BASELINES:
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        ids = env.sample_ids(None, seed=C.SPLIT_SEED)
        pool, _ = L.build_pool(ds, env, ids, baseline, base_probe)
        post = env.post_hoc(pool.state)
        y = np.asarray(post["y"], dtype=int)
        pos = y == 1
        n = pool.n
        obs0 = env.observe(pool.state)
        q = hard_probe.predict_obs(obs0)
        sev = L.observed_severity(obs0)
        gate_own, cal_n = calib_gate_own(ds, E.SequentialEnv(ds, "train"), baseline,
                                        base_probe, hard_probe)
        mask_q = q >= gate_own
        mask_sev = L.topk_mask(sev, int(mask_q.sum()))
        print(f"[{baseline}] 池 {n} 阳性 {int(pos.sum())} | gate(own calib)={gate_own:.4f} "
              f"calib池={cal_n} | 复核人数 q={int(mask_q.sum())} sev={int(mask_sev.sum())}")

        run_q = L.run_arm(ds, env, pool, base_probe, hard_probe, L.ARM_SELECTIVE,
                          l_max=LMAX, mask=mask_q)
        run_s = L.run_arm(ds, env, pool, base_probe, hard_probe, L.ARM_SEVERITY,
                          l_max=LMAX, mask=mask_sev)
        # 半区重叠：以"已答均分"的池中位数为界。**注意这是与门控不同的口径**：
        # 并列值多，中位数切出来的比例不是 50%；真正的门控是 top-k，其覆盖率也不等于 50%。
        half = sev >= np.median(sev)
        n_pos_q = int((pos & mask_q).sum())
        n_pos_sev = int((pos & mask_sev).sum())
        # 门槛并列的两种取法（供第三方复核对齐，避免"为什么你是 198、我是 197"）
        mask_q_strict = q > gate_own
        n_q_strict = int(mask_q_strict.sum())
        n_pos_q_strict = int((pos & mask_q_strict).sum())
        n_ties = int((q == gate_own).sum())
        for l in BUDGETS:
            pq, dq = run_q.p_at(l), np.minimum(run_q.depth, l)
            ps, dsn = run_s.p_at(l), np.minimum(run_s.depth, l)
            rq = pos & (pq >= L.STOP_TAU)
            rs = pos & (ps >= L.STOP_TAU)
            mc = V.mcnemar_exact(np.ones(int(pos.sum()), dtype=int),
                                 rq[pos].astype(int), rs[pos].astype(int))
            c = L.cluster_boot_rate_diff(np.asarray(post["pattern_hash"], dtype=object), rq, rs)
            rows.append({
                "baseline": baseline, "L": int(l), "info_scope": L.INFO_SCOPE,
                "pair": "q_gate_vs_severity_gate",
                "n_reviewed_q": int(mask_q.sum()), "n_reviewed_severity": int(mask_sev.sum()),
                "added_items_q": int(dq.sum()), "added_items_severity": int(dsn.sum()),
                "recovered_q": int(rq.sum()), "recovered_severity": int(rs.sum()),
                "delta_recovered": int(rq.sum() - rs.sum()),
                "delta_per_1000": c["diff_per_1000"], "lo": c["lo"], "hi": c["hi"],
                "point": c["diff_per_1000"],
                # 单位声明（env 复核发现 point 与 delta_recovered 不同量纲，容易读成同尺度相减）
                "point_unit": "per_1000",
                "point_counts": int(rq.sum() - rs.sum()),
                "denominator_pool_n": n,
                "point_denominator_note": ("point/lo/hi 的分母 = 该基线自己的复核池人数"
                                           "（fixed 1416 / dynamic 1323，跨基线不可直接比）；"
                                           "delta_recovered / point_counts 的单位是人数"),
                "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                "p_value_recommended": mc["p_value"], "p_value_test": "mcnemar_exact",
                "gate_source": "own_calib_median",
                "gate_value": gate_own, "calib_pool_n": cal_n,
                "pool_n": n, "pool_pos": int(pos.sum()),
                "gate_recall": V.n_gate(int(pos.sum())), "gate_records": V.n_gate(n),
                "threshold_from_calib": L.STOP_TAU, "threshold_selected_in_sample": False,
                "degenerate": False,
                # 人群重叠：被挽回者里落在"严重度下半区"的人数
                "recovered_outside_severe_half_q": int((rq & (~half)).sum()),
                "recovered_outside_severe_half_severity": int((rs & (~half)).sum()),
                # 两个口径都要写清，否则会与"门控内阳性"看起来矛盾
                "median_split_n": int(half.sum()),
                "median_split_positives": int((pos & half).sum()),
                "gate_positives_q": n_pos_q,
                "gate_positives_severity": n_pos_sev,
                # 门槛并列的另一种取法（q > gate，等号侧全排除），便于复核对齐
                "n_reviewed_q_strict": n_q_strict,
                "gate_positives_q_strict": n_pos_q_strict,
                "ties_at_gate": n_ties,
                "coverage_val_q": V.safe_ratio(int(mask_q.sum()), n),
                "coverage_val_severity": V.safe_ratio(int(mask_sev.sum()), n),
                "coverage_calib": "0.50（按 calib 池 q 的中位数标定）",
                "depth_per_subject": int(l),
                "positives_in_severe_half": int((pos & half).sum()),
                # 等效界（把每千人的 CI 换算成人数）：不显著 ≠ 等价，必须给出"能排除多大的差异"
                "delta_counts_lo": float(c["lo"]) * n / 1000.0 if np.isfinite(c["lo"]) else np.nan,
                "delta_counts_hi": float(c["hi"]) * n / 1000.0 if np.isfinite(c["hi"]) else np.nan,
                "note": ("同人数/同深度/同选题机制；唯一差别是挑谁用 q 还是用已答均分。"
                         "q 门槛在**该基线自己的 calib 池**上按 50% 分位标定，"
                         "但放到 val 池后实际覆盖 45.1%(fixed)/44.1%(dynamic)（见 coverage_val_*）；"
                         "point/lo/hi 单位=每 1000 人（分母=该基线复核池人数，两基线不同）；"
                         "delta_recovered/point_counts 单位=人数。"
                         "另注意：median_split_*（按已答均分中位数切半区，含并列，fixed 834 人/阳性 218）"
                         "与 gate_positives_*（真正门控内阳性，fixed 198）**不是同一分母**。"
                         "门槛并列的两种取法都列出：`q ≥ gate` → n_reviewed_q / gate_positives_q；"
                         "`q > gate` → n_reviewed_q_strict / gate_positives_q_strict"
                         f"（本基线并列 {n_ties} 人；等号侧全部纳入那一种才是主口径）。"
                         "复算注意：gate 必须用 `np.quantile` 的**全精度原值**"
                         "（fixed 0.5123015642166138 / dynamic 0.3280378580093384），"
                         "按 6 位小数硬编码会漏掉并列者（639→624、584→573）。"
                         "边界并列使 top-k 不唯一，tie-break 敏感性"
                         "（20 次随机重抽，Δ 落在 −3~+4 人）见 x_c/audit_c_verify_ties.csv。"
                         "**不显著 ≠ 等价**：本行 95% 聚类 CI 换算成人数为 "
                         f"[{float(c['lo']) * n / 1000:+.1f}, {float(c['hi']) * n / 1000:+.1f}]"
                         f"（每千人 [{float(c['lo']):+.2f}, {float(c['hi']):+.2f}]），"
                         "即只能排除 |Δ|>"
                         f"{max(abs(float(c['lo'])), abs(float(c['hi']))) * n / 1000:.1f}"
                         " 人的差异；结论是『未能排除（两阀不可区分）』，不是『已证明等价』"),
            })
            print(f"   L={l:2d}: q阀={int(rq.sum())} 严重度阀={int(rs.sum())} "
                  f"差={int(rq.sum()-rs.sum()):+d} p={mc['p_value']:.2e} "
                  f"({mc['b']}/{mc['c']}) 题量 {int(dq.sum())}/{int(dsn.sum())}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "c_confound_c6_pairs.csv", index=False, encoding="utf-8-sig")
    print(f"\n[完成] c_confound_c6_pairs.csv {len(df)} 行；用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
