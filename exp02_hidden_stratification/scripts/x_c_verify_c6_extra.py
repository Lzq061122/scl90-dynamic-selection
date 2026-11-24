r"""t12 追加核对（第 2 轮）：核对 e02c 新增的覆盖率/双分母列，并补算旧门控下的 McNemar。

只用 AUDIT_C 自己的 arm 实现（`x_c_audit.run_arm_mine`），不读 e02c 的派生列做定论。

    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\x_c_verify_c6_extra.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402
import x_c_audit as X  # noqa: E402
from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

GATES = {"fixed_high_value": 0.512302, "dynamic_greedy": 0.328038}


def main() -> int:
    ds = L.load_dataset()
    strata = D.build_strata(ds)
    bp = L.build_base_probe(ds)
    hp = L.build_hard_probe(ds, strata)
    old_gate = float(np.load(C.TRACE_DIR / "c_pool" / "gate.npy")[0])
    for baseline, g in GATES.items():
        pool = L.Pool.load(C.TRACE_DIR / "c_pool" /
                           f"pool_{C.REPORT_SPLIT}_{baseline}.npz", ds)
        y = ds.y[pool.rows].astype(int)
        env = E.SequentialEnv(ds, C.REPORT_SPLIT)
        obs = env.observe(pool.state)
        q0 = hp.predict_obs(obs)
        sev0 = L.observed_severity(obs)
        mk_q = q0 >= g
        k = int(mk_q.sum())
        mk_sev = L.topk_mask(sev0, k)
        s = np.sort(sev0)[::-1]
        tie_val = s[k - 1]
        print(f"\n=== {baseline}  (fair gate={g:.6f})")
        print(f"  q 门控: n={k} ({100*k/pool.n:.1f}%)  阳性={int((mk_q & (y == 1)).sum())}")
        print(f"  top{k} severity: 阳性={int((mk_sev & (y == 1)).sum())}")
        print(f"  边界并列: s[k-1]={tie_val:.4f} s[k]={s[k]:.4f} 相等={s[k-1] == s[k]}; "
              f"等于该值的 {int((sev0 == tie_val).sum())} 人, 其中阳性 "
              f"{int(((sev0 == tie_val) & (y == 1)).sum())}")
        print(f"  中位数半区: n={int((sev0 >= np.median(sev0)).sum())} "
              f"阳性={int(((sev0 >= np.median(sev0)) & (y == 1)).sum())}")
        # 旧门控（24.1% for dynamic）下 selective vs severity 的 McNemar
        mk_old = q0 >= old_gate
        sev_old = L.topk_mask(sev0, int(mk_old.sum()))
        r_sel = X.run_arm_mine(env, pool, bp, hp, mask=mk_old, l_max=10)
        r_sev = X.run_arm_mine(env, pool, bp, hp, mask=sev_old, l_max=10)
        pos = y == 1
        print(f"  旧门控 n={int(mk_old.sum())}（{100*int(mk_old.sum())/pool.n:.1f}%）")
        for l in (1, 3, 5, 10):
            a = (y == 1) & (X.p_at(r_sel, l) >= 0.5)
            b = (y == 1) & (X.p_at(r_sev, l) >= 0.5)
            mc = V.mcnemar_exact(np.ones(int(pos.sum()), int),
                                 a[pos].astype(int), b[pos].astype(int))
            print(f"    L={l}: selective {int(a.sum())} vs severity {int(b.sum())}"
                  f"  b/c={mc['b']}/{mc['c']}  p={mc['p_value']:.4g}"
                  f"  (仅各自 {int(a.sum())-int((a & b).sum())}/"
                  f"{int(b.sum())-int((a & b).sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
