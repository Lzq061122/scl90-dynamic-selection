"""R2/R3 数值自检：确认 `calib_ab` 估计的是标准 Calibration Slope，并展示与原版
OLS 斜率（`legacy_ols_slope`）的区别。输出直接打印，可重跑。

用法：
    $env:PYTHONPATH = "exp01_intrinsic\\src"
    python exp01_revision/scripts/r_selftest.py
"""

from __future__ import annotations

import numpy as np

import r_metrics_lib as lib


def main() -> None:
    rng = np.random.default_rng(20261124)
    n = 400_000
    lp = rng.normal(-1.0, 1.2, n)                 # 模型给出的 logit 预测
    p = 1.0 / (1.0 + np.exp(-lp))
    print("=" * 78)
    print("自检 1：已知真值的校准回归 — logit P(Y=1) = alpha + beta*logit(p)")
    print("=" * 78)
    print(f"{'true alpha':>10} {'true beta':>10} | {'est alpha':>10} {'est beta':>9} "
          f"{'conv':>5} | {'OLS slope':>10} {'OLS alpha':>10}")
    ok_all = True
    for a, b in [(0.0, 1.0), (-1.0, 1.4), (0.8, 0.5), (0.3, 0.85)]:
        q = 1.0 / (1.0 + np.exp(-(a + b * lp)))
        y = (rng.random(n) < q).astype(float)
        ah, bh, ok = lib.calib_ab(p, y)
        # OLS y ~ logit(p)（原版 metric_vector 的做法），用于对照
        A = np.column_stack([np.ones_like(lp), lib.logit(p)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        ok_all &= ok and abs(ah - a) < 0.02 and abs(bh - b) < 0.02
        print(f"{a:10.2f} {b:10.2f} | {ah:10.4f} {bh:9.4f} {str(ok):>5} | "
              f"{coef[1]:10.4f} {coef[0]:10.4f}")
    print(f"\n=> {'通过' if ok_all else '失败'}：calib_ab 能还原已知 (alpha, beta)")

    print()
    print("=" * 78)
    print("自检 2：什么情况下两者会分道扬镳（说明它们不是同一统计量）")
    print("=" * 78)
    print("构造：模型预测 p 的 logit 服从 N(0, 1.5)，真标签按 beta_true=0.6、alpha=0 生成。")
    print("理想：标准校准斜率 = 0.6（模型过度自信，需要压缩）；OLS 斜率会给出完全不同的数。")
    lp2 = rng.normal(0.0, 1.5, n)
    p2 = 1.0 / (1.0 + np.exp(-lp2))
    y2 = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.0 + 0.6 * lp2)))).astype(float)
    a2, b2, _ = lib.calib_ab(p2, y2)
    ols2 = lib.legacy_ols_slope(p2, y2)
    print(f"标准 Calibration Slope beta = {b2:.4f}（真值 0.6）")
    print(f"原版 OLS 斜率              = {ols2:.4f}")
    print(f"Brier = {lib.brier(p2, y2):.4f}；ECE(q10) = {lib.ece_summary(p2, y2)[0]:.4f}")
    print("=> OLS 斜率与 0.6 差距明显，且随 p 的分布尺度变化；把它当校准斜率（理想 1）解释必然出错。")

    print()
    print("=" * 78)
    print("自检 3：ECE / Reliability 的边界行为")
    print("=" * 78)
    y3 = (rng.random(20000) < 0.3).astype(float)
    p3 = np.full(20000, 0.3)                       # 完全校准的常数预测
    print(f"常数 0.3、观测率 0.3 -> ECE = {lib.ece_summary(p3, y3)[0]:.4f}（应≈0）")
    p4 = (y3 * 0.0 + 0.99)                         # 极端过度自信
    print(f"常数 0.99、观测率 0.3 -> ECE = {lib.ece_summary(p4, y3)[0]:.4f}（应≈0.69）")
    t = lib.reliability_table(p3 + rng.normal(0, 0.01, 20000), y3, n_bins=10)
    print(f"Reliability 表行数 = {len(t)}（分位分箱，重复边界已合并）；"
          f"总样本 {int(t['n'].sum())}")


if __name__ == "__main__":
    main()
