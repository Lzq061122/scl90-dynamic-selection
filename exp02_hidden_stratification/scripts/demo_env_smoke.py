r"""EXP-02 序贯环境最小可用示例（e02ab / e02c / e02de 照这个写实验）。

它证明四件事，全部用**真实历史作答**回放，不用任何伪造数据：

1. `fixed_high_value` 按训练集学到的题序提问（第 1 问必须是它排第一的题）；
2. 环境返回的分数与 `analysis_ready.csv` 里该受测者该题的真实作答**逐位相等**；
3. 状态正确累积：已答位置写回分数、未答位置保持 NaN、`n_asked` 单调 +1、
   `order` 记录提问顺序；**已答 0 分与未答 NaN 严格区分**；
4. 轨迹按规范落盘到 `outputs/_traces/`（不入库），字段齐全、可回读。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\demo_env_smoke.py
    python exp02_hidden_stratification\scripts\demo_env_smoke.py --n 5 --k 12

退出码 0 = 全部断言通过；任何一条不通过都会打印 FAIL 并返回非零。

复制到自己的脚本时的最小骨架
----------------------------
    from exp02 import config, data, env, policies, probe
    config.ensure_dirs()
    ds = data.get_dataset()
    e = env.SequentialEnv(ds, "val")             # 报告只用 val；test 留给 Lead
    ids = e.sample_ids(2000, seed=config.SPLIT_SEED)
    pol = policies.FixedHighValuePolicy.build(ds)     # train-only，自动断言
    pr = probe.MaskedProbe.fit(ds)                    # train-only，自动断言
    res = env.run_batch(e, ids, pol, k_max=10, probe=pr, threshold=0.5)
    y = e.post_hoc(res.state)["y"]                    # 事后评价通道
    env.write_traces(e, res, run="a_fixed_k10", strategy=pol.name)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-02 环境最小示例")
    ap.add_argument("--n", type=int, default=1, help="受测者数量（默认 1，正式实验一般 2000）")
    ap.add_argument("--k", type=int, default=8, help="固定题量 K")
    ap.add_argument("--split", default=C.REPORT_SPLIT, choices=list(C.SPLIT_NAMES))
    ap.add_argument("--seed", type=int, default=C.SPLIT_SEED)
    args = ap.parse_args()

    C.ensure_dirs()
    fails: list[str] = []

    def expect(cond: bool, name: str, detail: str = "") -> None:
        print(f"[{'OK  ' if cond else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
        if not cond:
            fails.append(name)

    ds = D.get_dataset()
    e = E.SequentialEnv(ds, args.split)
    ids = e.sample_ids(args.n, seed=args.seed + 3)

    pol = P.FixedHighValuePolicy.build(ds)             # 只用 train
    order = pol.order()
    expect(bool(pol.provenance.get("built_from") == "train"),
           "fixed_high_value 由训练集生成",
           f"n_train={pol.provenance.get('n_train')}")
    expect(order.size == C.N_ITEMS and np.unique(order).size == C.N_ITEMS,
           "题序是 1..90 的排列", f"first5={order[:5].tolist()}")
    expect(not bool(np.isin(ids, np.where(ds.split == "train")[0]).any()) or args.split == "train",
           f"评估对象来自 {args.split}（不与训练集重叠）")

    # ---------------------------------------------------------------- 逐步回放
    st = e.reset(ids)
    rows = np.arange(ids.size)
    print("\n--- 逐步回放（每题一问，题序来自 fixed_high_value）---")
    for step in range(args.k):
        obs = e.observe(st)
        nxt = pol.next_item(obs)                       # 唯一允许的信息通道
        expected_item = int(order[step])
        if step == 0:
            expect(bool(np.all(nxt == expected_item)),
                   "第 1 问等于题序第一名", f"item={expected_item}")
        expect(bool(np.all(nxt == order[obs["n_asked"]])),
               f"第 {step + 1} 问等于题序第 {step + 1} 位", f"items={nxt.tolist()}")

        # step 之前：该题必须是未答（NaN）
        pre = np.isnan(obs["scores"][rows, nxt - 1])
        expect(bool(pre.all()), f"  第 {step + 1} 题在提问前处于未答（NaN）状态")

        scores, st = e.step(st, nxt)
        truth = ds.X[ids, nxt - 1].astype(float)
        expect(bool(np.array_equal(scores, truth)),
               f"  环境返回真实作答（第 {step + 1} 题）", f"answers={scores.tolist()}")
        post = e.observe(st)
        expect(bool(np.allclose(post["scores"][rows, nxt - 1], truth)),
               f"  状态写回分数（第 {step + 1} 题）")
        expect(bool(np.all(post["n_asked"] == step + 1)),
               f"  n_asked == {step + 1}")
        expect(bool(np.array_equal(post["order"][rows, step], nxt)),
               f"  order[{step}] 记录了本次提问")

        nxt_item = int(order[step + 1]) if step + 1 < C.N_ITEMS else None
        if nxt_item is not None:
            expect(bool(np.isnan(post["scores"][rows, nxt_item - 1]).all()),
                   "  下一题仍为未答 NaN（状态没有被提前填满）")

    # ------------------------------------------------ 未答 NaN 与已答 0 分
    print("\n--- 未答 NaN vs 已答 0 分 ---")
    answered = st.answered
    zero_pos = np.argwhere(answered & (st.scores == 0.0))
    nan_pos = np.argwhere(~answered)
    if zero_pos.size:
        i, j = zero_pos[0]
        expect(float(st.scores[i, j]) == 0.0 and not np.isnan(st.scores[i, j]),
               "已答 0 分被记为 0.0（不是 NaN）", f"row={i} item={j + 1}")
    else:
        print("[note] 本批没有已答 0 分，跳过该正向样例（不是失败）")
    expect(bool(np.isnan(st.scores[~answered]).all()) and nan_pos.size > 0,
           "未答位置全部是 NaN（不是 0）", f"n_unanswered={int((~answered).sum())}")

    # ------------------------------------------------ 完整回放 + 概率轨迹 + 落盘
    print("\n--- run_batch：批量回放 + 概率轨迹 + 轨迹落盘 ---")
    pr = Q.MaskedProbe.fit(ds, np.where(ds.split == "train")[0][:3000],
                           seed=args.seed, n_draws=1)
    res = E.run_batch(e, ids, pol, k_max=args.k, probe=pr, threshold=0.5)
    y = e.post_hoc(res.state)["y"]
    print(f"  pred={res.pred.tolist()}   y_true={y.tolist()}   "
          f"p_final={np.round(res.p[:, -1], 3).tolist()}")
    expect(res.items.shape == (ids.size, args.k), "题号矩阵形状 (n, K)",
           str(res.items.shape))
    expect(bool(np.array_equal(
        res.answers.astype(int),
        ds.X[ids][rows[:, None], res.items.astype(int) - 1])),
        "批量回放的答案与真实答卷逐位一致")
    expect(bool(np.isfinite(res.p).all()) and bool(((res.p >= 0) & (res.p <= 1)).all()),
           "概率轨迹已记录且合法（每步 0..1）",
           f"p0={np.round(res.p[:, 0], 3).tolist()} -> pK={np.round(res.p[:, -1], 3).tolist()}")

    path = E.write_traces(e, res, run="demo", strategy=pol.name, append=False,
                          meta={"demo": True, "k_max": args.k, "seed": args.seed})
    back = E.read_traces(path)
    rec = back[0]
    print(f"  轨迹写入 {path}（{len(back)} 条）")
    expect(len(back) == ids.size, "轨迹条数等于受测者数")
    expect("record_id" not in rec, "轨迹不含 record_id")
    expect(len(rec["answers"]) == rec["stop_step"] == args.k, "轨迹答案长度 == 已答题量")
    expect(rec["items"][:5] == order[:5].tolist(), "轨迹题序与 fixed_high_value 题序一致")
    expect(all(rec["answers"][j] == int(ds.X[rec["row"], rec["items"][j] - 1])
               for j in range(len(rec["answers"]))), "轨迹答案与真实答卷一致")
    expect(str(path).startswith(str(C.TRACE_DIR)), "轨迹落在 outputs/_traces/（不入库）")
    expect(np.isfinite([rec["p_final"], rec["y_true"]]).all() and rec["pred"] in (0, 1),
           "轨迹含 p_final / 真实标签 / 判定", f"p_final={rec['p_final']:.3f}")

    print("\n--- 单条轨迹（第 1 位受测者，已脱敏字段）---")
    show = {k: rec[k] for k in ("uid", "strategy", "stop_step", "stop_reason", "pred",
                                 "p_final", "y_true", "group_true", "total_true", "items",
                                 "answers")}
    print(json.dumps(show, ensure_ascii=False, indent=2))

    print(f"\n通过 {len(fails) == 0}；失败项：{fails if fails else '无'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
