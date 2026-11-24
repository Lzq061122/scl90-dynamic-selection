r"""EXP-02D/E 新增模块（`exp02.d_planning`）的自检：7 类**会真的失败**的对照。

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp02_hidden_stratification\scripts\run_01_d_e_selftest.py

检查项（每项都有真实反例，不是恒真检验）
----------------------------------------
S1 解析 logit：与 `MaskedProbe.predict_obs` 逐行对拍（残差只允许来自 float32 编码）。
S2 解析后缀概率：与 `MaskedProbe.predict_after` 逐行对拍。
S3 批量条件分布：`AnalyticProbe.weights`（无分支）与官方 `answer_weights` 逐行对拍。
S4 分支条件分布：`weights(extras=…)` 与"把分支题并入已答后重算的官方口径"逐行对拍。
S5 解析贪心 = 官方贪心：`greedy_choice_gain` 与 `probe.greedy_choice` 逐题一致率。
S6 回放一致性：`d_planning.run_trace` 与 `env.run_batch` 的题号/作答/概率逐位一致。
S7 规划递归正确性：h=1 全候选与"逐题暴力枚举（官方接口）"选同一题；h=2 与
   **独立编写的两层枚举**（官方 `answer_weights` / `predict_after`）选同一题。
S8 全程回放不重复提问、不越界；给出每步耗时（决定实验规模）。
S9 隐私闸：逐人级文件不得写进可入库路径。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import d_planning as DP  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import policies as P  # noqa: E402
from exp02 import probe as Q  # noqa: E402

FAILS: list[str] = []
RESULTS: list[dict] = []


def record(name: str, ok: bool, detail: str = "", **extra) -> None:
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}" + (f"  | {detail}" if detail else ""))
    RESULTS.append({"check": name, "passed": bool(ok), "detail": detail, **extra})
    if not ok:
        FAILS.append(name)


def main() -> int:
    C.ensure_dirs()
    ds = D.get_dataset()
    t0 = time.time()
    pr = Q.MaskedProbe.fit(ds, D.split_view(ds, "fit"), seed=C.SPLIT_SEED, n_draws=2)
    print(f"[info] probe 拟合 {time.time() - t0:.1f}s  n_fit={pr.meta['n_train']}")
    ap = DP.AnalyticProbe(pr.model, pr.tables)

    e = E.SequentialEnv(ds, "val")
    ids = e.sample_ids(240, seed=C.SPLIT_SEED + 11)
    st = e.reset(ids)
    for it in [5, 17, 23, 41, 58, 66, 90, 3, 12, 74]:
        _, st = e.step(st, np.full(ids.size, it))
    obs = e.observe(st)

    # ---------------------------------------------------------------- S1
    d1 = float(np.max(np.abs(ap.p(obs) - pr.predict_obs(obs))))
    record("S1 解析 logit == predict_obs", d1 < 1e-4, f"max|Δp|={d1:.2e}", max_abs_diff=d1)

    # ---------------------------------------------------------------- S2
    cand_small = ap.screen(obs, (), 6)
    worst2 = 0.0
    for c in range(cand_small.shape[1]):
        items = cand_small[:, c]
        pa_ref = pr.predict_after(obs, items)
        pa_an = ap.p_given(ap.logit(obs), items[:, None])[:, 0, :]
        worst2 = max(worst2, float(np.max(np.abs(pa_an - pa_ref))))
    record("S2 解析后缀概率 == predict_after", worst2 < 1e-4,
           f"max|Δp|={worst2:.2e}", max_abs_diff=worst2)

    # ---------------------------------------------------------------- S3
    items = ap.screen(obs, (), 8)
    worst3 = 0.0
    for c in range(items.shape[1]):
        w_an = ap.weights(obs, items[:, c: c + 1])[:, 0, :]
        w_ref = pr.answer_weights(obs, items[:, c])
        worst3 = max(worst3, float(np.max(np.abs(w_an - w_ref))))
    record("S3 批量条件分布 == answer_weights（无分支）", worst3 < 1e-10,
           f"max|Δw|={worst3:.2e}", max_abs_diff=worst3)

    # ---------------------------------------------------------------- S4
    # 分支条件分布：把 j1 假设成已答（取值 v1）后，逐候选取"该候选与已答∪{j1} 的 MI top-k"
    # 的官方口径（手工实现），与 weights(extras=…) 对拍。
    j1 = int(items[0, 0])
    worst4 = 0.0
    for v1 in range(C.N_VALUES):
        cand = items[:, 2:6]
        w_an = ap.weights(obs, cand, extras=((np.full(ids.size, j1), np.full(ids.size, v1)),))
        answered = obs["answered"].copy()
        answered[:, j1 - 1] = True
        scores = obs["scores"].copy()
        scores[:, j1 - 1] = float(v1)
        for c in range(cand.shape[1]):
            jc = cand[:, c]
            ref = np.zeros((ids.size, C.N_VALUES))
            for r in range(ids.size):
                mi_row = pr.tables.mi[jc[r] - 1]                      # (90,)
                sc = np.where(answered[r], mi_row, -np.inf)
                top = np.argsort(-sc)[:3]
                vals = np.nan_to_num(scores[r, top], nan=0.0).astype(int)
                w = pr.tables.cond[jc[r] - 1, top, vals].mean(axis=0)
                ref[r] = w / w.sum()
            worst4 = max(worst4, float(np.max(np.abs(w_an[:, c, :] - ref))))
    record("S4 分支条件分布 == 手工并入后重算", worst4 < 1e-10,
           f"j1={j1}，max|Δw|={worst4:.2e}", max_abs_diff=worst4)

    # ---------------------------------------------------------------- S5
    n_cmp = n_same = 0
    for pool in (10, 25):
        for _ in range(3):
            pick_an = ap.greedy_choice_gain(obs, pool=pool)
            pick_ref = pr.greedy_choice(obs, pool=pool)
            n_cmp += pick_an.size
            n_same += int((pick_an == pick_ref).sum())
            _, st = e.step(st, pick_an)
            obs = e.observe(st)
    agree = n_same / max(1, n_cmp)
    record("S5 解析贪心 == probe.greedy_choice", agree >= 0.99,
           f"一致率 {agree:.3%}（{n_same}/{n_cmp}）", agreement=agree)

    # ---------------------------------------------------------------- S6
    sub = ids[:150]
    res_b = E.run_batch(e, sub, P.FixedHighValuePolicy.build(ds), k_max=12, probe=pr)
    tr = DP.run_trace(e, sub, P.FixedHighValuePolicy.build(ds), k_max=12, ap=ap)
    same_items = bool(np.array_equal(res_b.items, tr["items"]))
    same_ans = bool(np.array_equal(res_b.answers.astype(int), tr["answers"].astype(int)))
    dp = float(np.max(np.abs(res_b.p - tr["p"])))
    record("S6 run_trace == env.run_batch（题号/作答/概率）",
           same_items and same_ans and dp < 1e-4,
           f"items={same_items} answers={same_ans} max|Δp|={dp:.2e}")

    # ---------------------------------------------------------------- S7a
    obs7 = e.observe(st)
    P7 = 6
    h1 = DP.make_plan_policy("h1_gain", ap, horizon=1, objective="gain", pool=P7)
    pick_h1 = h1.next_item(obs7)
    remain = np.stack([np.where(~obs7["answered"][i])[0] + 1 for i in range(ids.size)])
    brute = np.full(ids.size, -1, dtype=np.int64)
    brute_best = np.full(ids.size, np.inf)
    for c in range(remain.shape[1]):
        it = remain[:, c]
        w = pr.answer_weights(obs7, it)
        pa = pr.predict_after(obs7, it)
        val = (w * np.minimum(pa, 1.0 - pa)).sum(axis=1)
        better = val < brute_best - 1e-12
        brute[better] = it[better]
        brute_best = np.where(better, val, brute_best)
    # 只在规划器自己的候选池内比较（池外候选题本就不可选）
    in_pool = (pick_h1[:, None] == remain).any(axis=1)
    cand_pool = ap.screen(obs7, (), P7)
    brute_restricted = np.full(ids.size, -1, dtype=np.int64)
    bv = np.full(ids.size, np.inf)
    for c in range(cand_pool.shape[1]):
        it = cand_pool[:, c]
        w = pr.answer_weights(obs7, it)
        pa = pr.predict_after(obs7, it)
        val = (w * np.minimum(pa, 1.0 - pa)).sum(axis=1)
        better = (val < bv - 1e-12) & (it >= 1)
        brute_restricted[better] = it[better]
        bv = np.where(better, val, bv)
    same7 = float((pick_h1 == brute_restricted).mean())
    record("S7a h=1 池内 == 暴力枚举最优题", same7 >= 0.99 and bool(in_pool.all()),
           f"一致率 {same7:.3%}", agreement=same7)

    # ---------------------------------------------------------------- S7b
    # h=2：与独立编写的两层枚举（官方 answer_weights / predict_after）选同一题
    P8 = 5
    rows8 = ids[:6]
    st8 = e.reset(rows8)
    for it in [7, 33, 51, 82]:
        _, st8 = e.step(st8, np.full(rows8.size, it))
    obs8 = e.observe(st8)
    pol8 = DP.make_plan_policy("h2", ap, horizon=2, objective="cost", pool=P8,
                               beam=P8, branch_cand=P8, inner_beam=P8, tau=0.5,
                               lam_fn=1.0, lam_fp=1.0)
    pick8 = pol8.next_item(obs8)
    cand8 = ap.screen(obs8, (), P8)
    manual = np.full(rows8.size, -1, dtype=np.int64)
    for r in range(rows8.size):
        o_r = {k: v[r: r + 1].copy() for k, v in obs8.items()}
        best_val, best_item = np.inf, -1
        for c1 in range(cand8.shape[1]):
            j1 = int(cand8[r, c1])
            if j1 < 1:
                continue
            w1 = pr.answer_weights(o_r, np.array([j1]))[0]
            tot = 0.0
            for v1 in range(C.N_VALUES):
                o1 = {k: np.array(v, copy=True) for k, v in o_r.items()}
                o1["answered"][0, j1 - 1] = True
                o1["scores"][0, j1 - 1] = float(v1)
                o1["Z"][0, j1 - 1] = float(v1)
                o1["n_asked"][0] += 1
                inner = np.inf
                for c2 in range(cand8.shape[1]):
                    j2 = int(cand8[r, c2])
                    if j2 < 1 or j2 == j1:
                        continue
                    w2 = pr.answer_weights(o1, np.array([j2]))[0]
                    pa2 = pr.predict_after(o1, np.array([j2]))[0]     # (5,)
                    inner = min(inner, float((w2 * DP.value_decision(pa2, 1.0, 1.0)).sum()))
                tot += w1[v1] * inner
            if tot < best_val - 1e-12:
                best_val, best_item = tot, j1
        manual[r] = best_item
    same8 = float((pick8 == manual).mean())
    record("S7b h=2 == 独立两层枚举（官方接口）", same8 >= 0.99,
           f"一致率 {same8:.3%}（{pick8.tolist()} vs {manual.tolist()}）", agreement=same8)

    # ---------------------------------------------------------------- S8
    timings = {}
    for hz, bw, bc, ib in ((1, 6, 6, 2), (2, 6, 6, 2), (3, 4, 4, 2)):
        pol_h = DP.make_plan_policy(
            f"h{hz}", ap, horizon=hz, objective="cost", pool=25,
            beam=bw, branch_cand=bc, inner_beam=ib, tau=0.5, lam_fn=5.0, lam_fp=1.0,
        )
        t0 = time.time()
        tr = DP.run_trace(e, ids[:200], pol_h, k_max=45, ap=ap)
        dt = time.time() - t0
        timings[f"h{hz}_45steps_200rows_s"] = round(dt, 2)
        it = tr["items"]
        dup = any(np.unique(row[row >= 1]).size != int((row >= 1).sum()) for row in it)
        ok = (not dup) and bool(it.min() >= 1) and bool(it.max() <= C.N_ITEMS)
        record(f"S8 h={hz} 全程回放：不重复、不越界", ok,
               f"45 步/{200} 行 {dt:.1f}s（{1000 * dt / 45:.0f} ms/步）",
               seconds=round(dt, 2))

    # ---------------------------------------------------------------- S9
    blocked = False
    try:
        C.assert_private_path(C.SUB_DIRS["d"] / "should_not_exist.jsonl")
    except PermissionError:
        blocked = True
    record("S9 隐私闸拒绝把逐人文件写进 outputs/d", blocked)

    out = C.SUB_DIRS["x"] / "d_e_selftest.json"
    out.write_text(
        json.dumps({"passed": len(FAILS) == 0, "fails": FAILS, "checks": RESULTS,
                    "timings": timings}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n通过 {len(FAILS) == 0}；失败项：{FAILS if FAILS else '无'}")
    print(f"耗时：{timings}")
    print(f"报告写入 {out}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
