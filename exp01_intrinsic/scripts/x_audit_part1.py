# -*- coding: utf-8 -*-
"""EXP-01 第一批复核（verifier）：数据口径 + 共享模块审计。

只读输入（不修改任何历史文件）：
    个人研究/scl90/phase1_audit/outputs/analysis_ready.csv
    scl90-dynamic-selection/outputs/split_manifest.json
    phase3_positive_heterogeneity/outputs/{group_distribution,group_by_split,
        components_overlap,sample_margins,subgroup_metrics}.csv
    exp01_intrinsic/src/exp01/{config,data,stats}.py（行为对拍）

只写输出：
    exp01_intrinsic/outputs/x/audit_checks_part1.csv
    exp01_intrinsic/outputs/x/part1_detail.json

运行（在 exp01_intrinsic/ 下）：
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"
    python scripts/x_audit_part1.py

设计原则：
1. 标签与划分**独立重算**：本脚本不使用 p3c 的 compute_components / group_codes /
   frozen_split 得到答案，而是自己写一遍（不同实现风格），再与共享模块和历史
   冻结产物逐条对拍。
2. 结论三分：可采信 / 需修正 / blocker；清单项标「清单项」（供第二批核对）。
3. 所有随机过程固定种子，可在干净进程逐位复现。
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
PKG_ROOT = HERE.parents[1]                       # exp01_intrinsic/
REPO_ROOT = PKG_ROOT.parent                      # scl90-dynamic-selection/
sys.path.insert(0, str(PKG_ROOT / "src"))

OUT_DIR = PKG_ROOT / "outputs" / "x"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_READY = Path(
    r"E:\lzq的文件\大学\03_竞赛与项目\心理组\个人研究\scl90\phase1_audit\outputs"
    r"\analysis_ready.csv"
)
FROZEN_SHA256 = "0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c"
P3_OUT = REPO_ROOT / "phase3_positive_heterogeneity" / "outputs"
ROOT_OUT = REPO_ROOT / "outputs"

# ---------------------------------------------------------------------------
# 独立实现的冻结口径（数值来源：data_audit.md §7 / p3c.config；本脚本自带一份，
# 用于验证共享模块没有偷偷改口径）
# ---------------------------------------------------------------------------
C1_THR = 70          # total >= 70
C2_THR = 43          # pst > 43（严格大于）
C3_THR = 1.0         # max factor mean >= 1.0

FACTOR_ITEMS_INDEP = {
    "somatisation": [1, 4, 12, 27, 40, 42, 48, 49, 52, 53, 56, 58],
    "obsessive": [3, 9, 10, 28, 38, 45, 46, 51, 55, 65],
    "relationship": [6, 21, 34, 36, 37, 41, 61, 69, 73],
    "depression": [5, 14, 15, 20, 22, 26, 29, 30, 31, 32, 54, 71, 79],
    "anxiety": [2, 17, 23, 33, 39, 57, 72, 78, 80, 86],
    "Hostility": [11, 24, 63, 67, 74, 81],
    "Terrorism": [13, 25, 47, 50, 70, 75, 82],
    "paranoia": [8, 18, 43, 68, 76, 83],
    "Psychotic": [7, 16, 35, 62, 77, 84, 85, 87, 88, 90],
}
FACTOR_ORDER_INDEP = [
    "somatisation", "obsessive", "relationship", "depression", "anxiety",
    "Hostility", "Terrorism", "paranoia", "Psychotic",
]
BITS_TO_GROUP = {
    (0, 0, 0): 0, (1, 0, 0): 1, (0, 1, 0): 2, (0, 0, 1): 3,
    (1, 1, 0): 4, (1, 0, 1): 5, (0, 1, 1): 6, (1, 1, 1): 7,
}
GROUP_TO_BITS = {v: k for k, v in BITS_TO_GROUP.items()}

ROWS: list[dict] = []


def add(check_id, category, expectation, measured, verdict,
        evidence="", note="", severity="-") -> None:
    ROWS.append(
        {
            "check_id": check_id,
            "category": category,
            "expectation": expectation,
            "measured": measured if isinstance(measured, str) else str(measured),
            "verdict": verdict,
            "severity": severity,
            "evidence": evidence,
            "note": note,
        }
    )
    flag = {"可采信": "OK  ", "需修正": "WARN", "blocker": "FAIL", "清单项": "TODO"}[verdict]
    print(f"[{flag}] {check_id:<6} {str(measured)[:150]}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 独立实现：标签、模式哈希、划分、裕度
# ---------------------------------------------------------------------------
def independent_labels(X: np.ndarray) -> dict:
    total = X.sum(axis=1).astype(np.int64)
    pst = (X > 0).sum(axis=1).astype(np.int64)
    fac = np.column_stack(
        [X[:, np.asarray(FACTOR_ITEMS_INDEP[n]) - 1].mean(axis=1) for n in FACTOR_ORDER_INDEP]
    )
    max_fac = fac.max(axis=1)
    c1 = (total >= C1_THR).astype(np.int8)
    c2 = (pst > C2_THR).astype(np.int8)
    c3 = (max_fac >= C3_THR).astype(np.int8)
    group = np.array([BITS_TO_GROUP[(int(a), int(b), int(c))]
                      for a, b, c in zip(c1, c2, c3)], dtype=np.int8)
    return {
        "total": total, "pst": pst, "factor_means": fac, "max_factor_mean": max_fac,
        "c1": c1, "c2": c2, "c3": c3, "group": group, "y": (group > 0).astype(np.int8),
    }


def pattern_hash_indep(X: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[0], dtype=object)
    for i, row in enumerate(np.ascontiguousarray(X, dtype=np.uint8)):
        out[i] = hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest()
    return out


def independent_group_split(y, hashes, seed, fractions=(0.70, 0.15, 0.15)) -> np.ndarray:
    """按 pattern_hash 分组的 70/15/15 划分（独立实现，用于对拍 p3c.frozen_split）。

    1. 每个聚类内标签必须一致；
    2. 每个标签层内先 rng.shuffle 组 id，再按组大小降序稳定排序；
    3. 依次分配到当前缺口最大的集合。
    """
    keys = np.asarray(hashes).astype(str)
    uniq = np.unique(keys)
    index_of = {h: i for i, h in enumerate(uniq)}
    n_groups = uniq.size
    label = np.empty(n_groups, dtype=np.int64)
    size = np.zeros(n_groups, dtype=np.int64)
    buckets: list[list[int]] = [[] for _ in range(n_groups)]
    for rec, h in enumerate(keys):
        buckets[index_of[h]].append(rec)
    yv = np.asarray(y)
    for gi, rows in enumerate(buckets):
        rows_arr = np.asarray(rows, dtype=np.int64)
        labs = np.unique(yv[rows_arr])
        if labs.size != 1:
            raise RuntimeError(f"聚类 {gi} 内标签不一致：{labs}")
        label[gi] = int(labs[0])
        size[gi] = rows_arr.size

    rng = np.random.default_rng(seed)
    assign = np.full(n_groups, -1, dtype=np.int64)
    for cls in np.unique(label):
        gids = np.where(label == cls)[0]
        rng.shuffle(gids)
        gids = gids[np.argsort(-size[gids], kind="stable")]
        target = np.asarray(fractions, dtype=float) * size[gids].sum()
        filled = np.zeros(3, dtype=float)
        for gid in gids:
            k = int(np.argmax(target - filled))
            assign[gid] = k
            filled[k] += size[gid]
    names = np.asarray(["train", "val", "test"], dtype=object)
    out = np.empty(keys.size, dtype=object)
    for gi, rows in enumerate(buckets):
        out[np.asarray(rows, dtype=np.int64)] = names[assign[gi]]
    return out.astype(str)


def independent_margins(total, pst, max_fac, ddof: int = 0, c2_strict: bool = True) -> dict:
    m1 = np.asarray(total, dtype=float) - C1_THR
    m2 = np.asarray(pst, dtype=float) - C2_THR
    m3 = np.asarray(max_fac, dtype=float) - C3_THR
    sd = np.array([m1.std(ddof=ddof) or 1.0, m2.std(ddof=ddof) or 1.0, m3.std(ddof=ddof) or 1.0])
    z1, z2, z3 = m1 / sd[0], m2 / sd[1], m3 / sd[2]
    sat = np.column_stack([m1 >= 0, (m2 > 0) if c2_strict else (m2 >= 0), m3 >= 0])
    zs = np.column_stack([z1, z2, z3])
    min_sat = np.where(sat.any(axis=1), np.where(sat, zs, np.inf).min(axis=1), np.nan)
    max_sat = np.where(sat.any(axis=1), np.where(sat, zs, -np.inf).max(axis=1), np.nan)
    signed = np.where(sat.any(axis=1), min_sat, zs.max(axis=1))
    return {"m1": m1, "m2": m2, "m3": m3, "z1": z1, "z2": z2, "z3": z3,
            "min_sat": min_sat, "max_sat": max_sat, "signed": signed,
            "sd": sd, "n_satisfied": sat.sum(axis=1)}


# ---------------------------------------------------------------------------
def main() -> int:
    detail: dict = {}
    detail["env"] = {"python": sys.version.split()[0], "platform": platform.platform(),
                     "numpy": np.__version__, "pandas": pd.__version__}
    import scipy
    import sklearn
    detail["env"]["scipy"] = scipy.__version__
    detail["env"]["sklearn"] = sklearn.__version__
    print(json.dumps(detail["env"], ensure_ascii=False))

    # =====================================================================
    # 0. 数据指纹
    # =====================================================================
    sha = sha256_file(ANALYSIS_READY)
    add("D01", "数据指纹", f"SHA256 == {FROZEN_SHA256[:16]}…",
        "一致" if sha == FROZEN_SHA256 else f"不一致：{sha}",
        "可采信" if sha == FROZEN_SHA256 else "blocker", str(ANALYSIS_READY))

    df = pd.read_csv(ANALYSIS_READY)
    item_cols = [f"S{i}" for i in range(1, 91)]
    missing = [c for c in item_cols if c not in df.columns]
    X = df[item_cols].to_numpy()
    has_nan = bool(pd.isna(df[item_cols]).any().any())
    detail["data"] = {"shape": list(df.shape), "n_rows": int(len(df)),
                      "missing_item_cols": missing,
                      "item_dtype": sorted({str(t) for t in df[item_cols].dtypes}),
                      "has_nan": has_nan, "min": int(X.min()), "max": int(X.max())}
    add("D02", "数据规模", "行数 14371、90 题列齐全、0–4 整数、无缺失",
        f"rows={len(df)}, cols={df.shape[1]}, 缺题列={len(missing)}, "
        f"min={X.min()}, max={X.max()}, NaN={has_nan}, dtype={detail['data']['item_dtype']}",
        "可采信" if (len(df) == 14371 and not missing and X.min() == 0
                     and X.max() == 4 and not has_nan) else "blocker", str(ANALYSIS_READY))

    lab = independent_labels(X)
    hashes = pattern_hash_indep(X)
    counts = {g: int((lab["group"] == g).sum()) for g in range(8)}
    n_pos = int(lab["y"].sum())
    detail["groups"] = {"counts": counts, "n_positive": n_pos,
                        "positive_rate": n_pos / len(df)}

    # =====================================================================
    # 1. 口径对账（独立重算 vs 冻结记录）
    # =====================================================================
    gd = pd.read_csv(P3_OUT / "group_distribution.csv")
    mism = [f"{r['group']}: 实测{counts[int(str(r['group'])[1])]} vs 冻结{int(r['n'])}"
            for _, r in gd.iterrows() if counts[int(str(r["group"])[1])] != int(r["n"])]
    add("L01", "口径复核", "G0..G7 计数与 group_distribution.csv 逐条一致",
        "全部一致：" + ", ".join(f"G{g}={counts[g]}" for g in range(8)) if not mism
        else "; ".join(mism),
        "可采信" if not mism else "blocker",
        "phase3_positive_heterogeneity/outputs/group_distribution.csv")

    bit_mism = []
    for _, r in gd.iterrows():
        g = int(str(r["group"])[1])
        sel = lab["group"] == g
        if not sel.any():
            continue
        got = (int(lab["c1"][sel].max()), int(lab["c2"][sel].max()), int(lab["c3"][sel].max()))
        want = (int(r["c1"]), int(r["c2"]), int(r["c3"]))
        if got != want:
            bit_mism.append(f"{r['group']}: 实测{got} vs 声明{want}")
    add("L02", "口径复核", "每个 G 组的 (C1,C2,C3) 位模式与 group_distribution.csv 的 c1/c2/c3 列一致",
        "全部一致" if not bit_mism else "; ".join(bit_mism),
        "可采信" if not bit_mism else "blocker", "group_distribution.csv 的 c1/c2/c3 列")

    add("L03", "口径复核", "R0 阳性总数 6302、阳性率 43.85%",
        f"实测 n_positive={n_pos}, rate={n_pos / len(df):.6f}",
        "可采信" if n_pos == 6302 else "blocker", "data_audit.md §7")

    c1_n, c2_n, c3_n = int(lab["c1"].sum()), int(lab["c2"].sum()), int(lab["c3"].sum())
    add("L04", "口径复核", "单项条件命中数 C1=2908, C2=3054, C3=6218（data_audit §7 表）",
        f"C1={c1_n}, C2={c2_n}, C3={c3_n}",
        "可采信" if (c1_n, c2_n, c3_n) == (2908, 3054, 6218) else "blocker", "data_audit.md §7")

    co = pd.read_csv(P3_OUT / "components_overlap.csv")
    co_mism = [f"{r['group']}: 实测{counts[int(str(r['group'])[1])]} vs 冻结{int(r['n'])}"
               for _, r in co.iterrows() if counts[int(str(r["group"])[1])] != int(r["n"])]
    add("L05", "口径复核", "components_overlap.csv 的 8 种组合计数逐条一致",
        "全部一致" if not co_mism else "; ".join(co_mism),
        "可采信" if not co_mism else "blocker", "components_overlap.csv")

    # =====================================================================
    # 2. 与共享模块 exp01.data.get_dataset() 逐字段对拍
    # =====================================================================
    from exp01 import config as E, data as D, stats as S

    ds = D.get_dataset()
    detail["shared"] = {"seed": int(ds.seed), "sha256_ok": bool(ds.sha256_ok)}

    def cmp_arr(name, a, b, close=False):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return f"{name}: 形状不一致 {a.shape} vs {b.shape}", False
        if not close:
            bad = int((a != b).sum())
            return f"{name}: 不一致 {bad} 条", bad == 0
        d = float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))
        return f"{name}: max|diff|={d:.3e}", d < 1e-12

    pairs = [("y", ds.y, lab["y"]), ("total", ds.total, lab["total"]),
             ("pst", ds.pst, lab["pst"]), ("c1", ds.c1, lab["c1"]),
             ("c2", ds.c2, lab["c2"]), ("c3", ds.c3, lab["c3"]),
             ("group_code", ds.group_code, lab["group"]),
             ("group_name", ds.group_name, np.asarray([f"G{int(g)}" for g in lab["group"]], dtype=object)),
             ("pattern_hash", ds.pattern_hash, hashes)]
    msgs, ok_all = [], True
    for name, a, b in pairs:
        m, ok = cmp_arr(name, a, b)
        msgs.append(m)
        ok_all &= ok
    for name, a, b in [("max_factor_mean", ds.max_factor_mean, lab["max_factor_mean"]),
                       ("factor_means", ds.factor_means, lab["factor_means"])]:
        m, ok = cmp_arr(name, a, b, close=True)
        msgs.append(m)
        ok_all &= ok
    add("S01", "共享模块",
        "exp01.data 的 y/c1/c2/c3/group/total/pst/factor_means/pattern_hash 与独立重算逐条一致",
        "；".join(msgs), "可采信" if ok_all else "blocker", "src/exp01/data.py:139-199")

    bits_ok, bit_detail = True, []
    for g in range(8):
        want = tuple(int(v) for v in E.GROUP_BITS[f"G{g}"])
        sel = lab["group"] == g
        got = (int(lab["c1"][sel].max()), int(lab["c2"][sel].max()), int(lab["c3"][sel].max())) \
            if sel.any() else GROUP_TO_BITS[g]
        bit_detail.append(f"G{g}:{tuple(got)}")
        bits_ok &= (tuple(got) == want == GROUP_TO_BITS[g])
    add("S02", "共享模块", "exp01.config.GROUP_BITS 与实测 (C1,C2,C3) 位模式（含空组）一致",
        "；".join(bit_detail), "可采信" if bits_ok else "blocker", "src/exp01/config.py:77-80")

    import importlib.util

    def load_const_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                  # 纯常量模块，无写副作用
        return mod

    p3c_cfg = load_const_module("_p3c_config_probe",
                                REPO_ROOT / "phase3_positive_heterogeneity" / "src" / "p3c" / "config.py")
    scl_cfg = load_const_module("_scl90ml_config_probe",
                                REPO_ROOT / "src" / "scl90ml" / "config.py")

    thr = {"exp01": (E.C1_TOTAL_THRESHOLD, E.C2_PST_THRESHOLD, E.C3_FACTOR_THRESHOLD),
           "p3c": (p3c_cfg.C1_TOTAL_THRESHOLD, p3c_cfg.C2_PST_THRESHOLD, p3c_cfg.C3_FACTOR_THRESHOLD),
           "scl90ml": (scl_cfg.C1_TOTAL_THRESHOLD, scl_cfg.C2_PST_THRESHOLD, scl_cfg.C3_FACTOR_THRESHOLD)}
    thr_ok = len(set(thr.values())) == 1 and thr["exp01"] == (70, 43, 1.0)
    add("S03", "共享模块", "C1/C2/C3 阈值在 exp01 / p3c / scl90ml 三处一致且为 (70,43,1.0)",
        json.dumps(thr, ensure_ascii=False), "可采信" if thr_ok else "blocker",
        "src/exp01/config.py:49-51")

    add("S04", "共享模块", "共享模块声称「标签口径不重定义」是否字面成立",
        "阈值、MAIN_FACTORS、GROUP_BITS 在 exp01/config.py 内被重新硬编码（数值一致，但非 import）",
        "需修正",
        "src/exp01/config.py:49-80 与 p3c/config.py:60-132 重复声明同一组常量",
        "当前数值逐字一致，不产生结果偏差；但任一侧单独修改会静默分叉，"
        "且违反 config.py 文件头「不重定义」的自我声明。建议改为 from p3c.config import ... 后断言相等。",
        severity="minor")

    fac_ok = (D.FACTOR_ITEMS == p3c_cfg.FACTOR_ITEMS == scl_cfg.FACTOR_ITEMS == FACTOR_ITEMS_INDEP
              and list(E.MAIN_FACTORS) == list(p3c_cfg.MAIN_FACTORS)
              and list(E.MAIN_FACTORS) == FACTOR_ORDER_INDEP)
    add("S05", "共享模块", "FACTOR_ITEMS / MAIN_FACTORS 在 exp01、p3c、scl90ml 与本脚本四处一致",
        "四处一致" if fac_ok else "存在不一致", "可采信" if fac_ok else "blocker",
        "src/exp01/data.py:41 re-export p3c.config")

    add("S06", "共享模块", "共享模块把 max_factor_mean 的 argmax 用作 C3 触发因子是否有歧义",
        "C3 用 np.argmax(factor_means) 取单一触发因子；当多个因子均分并列 ≥1 时只报第一个（按 MAIN_FACTORS 顺序）",
        "需修正", "src/exp01/data.py:233-235（dominant_factor）",
        "spec §4 EXP-01A 要求 a_c3_factor_trigger.csv 统计 argmax 分布**并**给出并列情况计数。"
        "dominant_factor 本身正确，但必须同时输出 ties 计数，不能把唯一 argmax 当作「唯一触发因子」。",
        severity="major")

    cache_path = PKG_ROOT / "outputs" / "cache" / f"base_seed{E.SPLIT_SEED}.npz"
    add("S07", "共享模块", "get_dataset 的缓存是否被读取（写而不读会造成误导）",
        f"缓存文件存在={cache_path.exists()}，但 get_dataset 只在不存在时写入、从不读取，"
        "每次调用都完整重算",
        "需修正", "src/exp01/data.py:156-176",
        "不影响结果正确性（重算而非读缓存），但缓存文件会被误认为是权威中间产物；"
        "若有人手工改缓存并期待生效会白忙。建议要么真正读缓存并校验参数，要么删掉写入逻辑。",
        severity="minor")

    add("S08", "共享模块", "共享模块对标签/划分是「转发同一实现」还是「独立复核」",
        "exp01.data 直接调用 p3c.data.load_dataset / frozen_split，属同一实现转发："
        "p3c 若错，共享模块必错；本轮的口径独立性由本审计脚本的独立重算提供（L01–L05/P01–P06 全 0 差异）",
        "可采信", "src/exp01/data.py:37-41,148-152",
        "结论可采信的前提是：任何引用 exp01.data 结果的地方，都应以本表的独立重算为对账基准，"
        "而不是以『共享模块通过自检』作为口径正确的证据。")

    # =====================================================================
    # 3. 划分复核
    # =====================================================================
    split_indep = independent_group_split(lab["y"], hashes, E.SPLIT_SEED)
    bad = int((split_indep != ds.split).sum())
    add("P01", "划分复核", "独立重实现的 frozen_split 与 exp01.data.get_dataset().split 逐条 0 差异",
        f"不一致记录数 = {bad} / {len(df)}", "可采信" if bad == 0 else "blocker",
        "independent_group_split(seed=20261021) vs p3c.data.frozen_split")

    man = json.loads((ROOT_OUT / "split_manifest.json").read_text(encoding="utf-8"))
    cnt = {s: int((split_indep == s).sum()) for s in ("train", "val", "test")}
    pos = {s: int(lab["y"][split_indep == s].sum()) for s in ("train", "val", "test")}
    p_mism = []
    if man["n_records"] != len(df):
        p_mism.append(f"n_records {man['n_records']} != {len(df)}")
    if man["seed"] != E.SPLIT_SEED:
        p_mism.append(f"seed {man['seed']} != {E.SPLIT_SEED}")
    for row in man["split_counts"]:
        s = row["split"]
        if cnt[s] != row["n_records"]:
            p_mism.append(f"{s} n_records {cnt[s]} != {row['n_records']}")
        if pos[s] != row["n_positive"]:
            p_mism.append(f"{s} n_positive {pos[s]} != {row['n_positive']}")
        if abs(pos[s] / cnt[s] - row["positive_rate"]) > 1e-12:
            p_mism.append(f"{s} rate {pos[s] / cnt[s]:.12f} != {row['positive_rate']:.12f}")
    add("P02", "划分复核", "split_manifest.json 的 seed / 记录数 / 阳性数 / 阳性率逐条一致",
        f"{cnt['train']}/{cnt['val']}/{cnt['test']}；阳性 {pos['train']}/{pos['val']}/{pos['test']}"
        if not p_mism else "; ".join(p_mism),
        "可采信" if not p_mism else "blocker", "outputs/split_manifest.json")

    add("P03", "划分复核", "测试集恰为 2155 条（spec §0 历史使用声明的前提）",
        f"test n={cnt['test']}", "可采信" if cnt["test"] == 2155 else "blocker",
        "EXPERIMENT_SPEC_EXP01.md:17")

    gbs = pd.read_csv(P3_OUT / "group_by_split.csv")
    gbs_mism = []
    for _, r in gbs.iterrows():
        g = int(str(r["group"])[1])
        sub = lab["group"] == g
        if int(sub.sum()) != int(r["n_total"]):
            gbs_mism.append(f"{r['group']}/total 实测{int(sub.sum())} vs 冻结{int(r['n_total'])}")
        for s, col in (("train", "n_train"), ("val", "n_val"), ("test", "n_test")):
            got = int((sub & (split_indep == s)).sum())
            if got != int(r[col]):
                gbs_mism.append(f"{r['group']}/{s} 实测{got} vs 冻结{int(r[col])}")
    add("P04", "划分复核", "group_by_split.csv 的 8 组 × (total/train/val/test) 逐个一致",
        "全部一致" if not gbs_mism else "; ".join(gbs_mism),
        "可采信" if not gbs_mism else "blocker", "group_by_split.csv")

    cross = sum(1 for h in np.unique(hashes) if len(set(split_indep[hashes == h].tolist())) > 1)
    add("P05", "划分复核", "任一作答模式不跨 train/val/test（防重复模式泄漏）",
        f"跨集合模式数 = {cross}", "可采信" if cross == 0 else "blocker",
        "p3c.data.frozen_split 文档")

    zero = lab["total"] == 0
    z_by = {s: int((zero & (split_indep == s)).sum()) for s in ("train", "val", "test")}
    add("P06", "划分复核", "全零答卷 726 份且整体落在 train（val/test 各 0）",
        f"total==0 共 {int(zero.sum())} 份；train={z_by['train']}, val={z_by['val']}, test={z_by['test']}；"
        f"全零记录阳性数={int(lab['y'][zero].sum())}",
        "可采信" if (int(zero.sum()) == 726 and z_by["train"] == 726
                     and z_by["val"] == 0 and z_by["test"] == 0 and int(lab["y"][zero].sum()) == 0)
        else "blocker", "README.md:100 / data_audit.md §8")

    seed_rows = []
    for sd in E.SEEDS:
        if sd == E.SPLIT_SEED:
            continue
        sp = independent_group_split(lab["y"], hashes, sd)
        seed_rows.append({"seed": sd,
                          **{s: int((sp == s).sum()) for s in ("train", "val", "test")},
                          "cross": sum(1 for h in np.unique(hashes)
                                       if len(set(sp[hashes == h].tolist())) > 1),
                          "test_pos": int(lab["y"][sp == "test"].sum())})
    detail["other_seeds"] = seed_rows
    add("P07", "划分复核", "种子 20261022–24 可复现且无跨集合模式（无历史冻结记录可比）",
        "; ".join(f"{r['seed']}: {r['train']}/{r['val']}/{r['test']} cross={r['cross']} "
                  f"test_pos={r['test_pos']}" for r in seed_rows),
        "可采信" if all(r["cross"] == 0 for r in seed_rows) else "blocker",
        "EXPERIMENT_SPEC_EXP01.md:66",
        "这三个种子没有历史冻结产物，只能做内部一致性核对，不能做外部对账。")

    # =====================================================================
    # 4. 边界裕度（margins）定义审计
    # =====================================================================
    ind = independent_margins(lab["total"], lab["pst"], lab["max_factor_mean"], ddof=0)
    names5 = ["m1_total", "m2_pst", "m3_factor", "min_satisfied_margin", "dist_to_boundary"]
    ref5 = [ind["m1"], ind["m2"], ind["m3"], ind["min_sat"], ind["signed"]]
    m5 = []
    for name, ref in zip(names5, ref5):
        a = ds.margins[:, names5.index(name)]
        same_nan = np.array_equal(np.isnan(a), np.isnan(ref))
        d = float(np.nanmax(np.abs(a - ref))) if np.isfinite(a).any() else 0.0
        if (not same_nan) or d > 1e-12:
            m5.append(f"{name}: nan一致={same_nan}, max|diff|={d:.3e}")
    add("M01", "边界裕度", "compute_margins 的 5 列与独立重算逐列一致（ddof=0、C2 严格）",
        "5 列全部一致" if not m5 else "; ".join(m5),
        "可采信" if not m5 else "blocker", "src/exp01/data.py:90-124")

    dcol = ds.margins[:, 4]
    neg, posi = ds.y == 0, ds.y == 1
    add("M02", "边界裕度",
        "dist_to_boundary 按 data.py:86/97-98 的表述应为「-max(标准化裕度)」且全列 ≤0",
        f"实测：阳性 {int((dcol[posi] > 0).sum())} 正 / {int((dcol[posi] == 0).sum())} 零 / "
        f"{int((dcol[posi] < 0).sum())} 负；阴性 {int((dcol[neg] > 0).sum())} 正 / "
        f"{int((dcol[neg] < 0).sum())} 负 → 该列是**带符号的最近边界距离**"
        f"（正=已越过最近边界，0=正好压在已满足条件的边界上，负=尚未越过）",
        "需修正", "src/exp01/data.py:81-87（MARGIN_COLUMNS 注释）与 :90-124（实现）互相矛盾",
        "数值本身正确（阳性取已满足条件的 min z，阴性取全部 z 的 max），错的是文档措辞与符号约定："
        "文档写「取负后的距离」，实现未取负。EXP-01A 若按文档期望「非负距离」给 "
        "a_boundary_margins.csv 分位数或画 a_margin_dist.png，会把符号读反（阳性变成「大负数」）。"
        "必须统一表述，并在 SUMMARY 说明 0 值（889 条阳性正好压在边界上）的含义。",
        severity="major")

    sm = pd.read_csv(P3_OUT / "sample_margins.csv")
    ind1 = independent_margins(lab["total"], lab["pst"], lab["max_factor_mean"], ddof=1)
    legacy = independent_margins(lab["total"], lab["pst"], lab["max_factor_mean"],
                                 ddof=1, c2_strict=False)   # 复刻 phase3: 把 pst>=43 视为满足
    n_pst43 = int((lab["pst"] == 43).sum())
    sm_min = sm["min_satisfied_margin"].to_numpy()
    sm_nsat = sm["n_satisfied"].to_numpy()
    d_m1 = float(np.nanmax(np.abs(sm["margin_c1"].to_numpy() - ind1["z1"])))
    rep_ok = (np.array_equal(np.isnan(sm_min), np.isnan(legacy["min_sat"]))
              and float(np.nanmax(np.abs(sm_min - legacy["min_sat"]))) < 1e-12
              and int((sm_nsat != legacy["n_satisfied"]).sum()) == 0)
    n_nan_diff = int((np.isnan(sm_min) != np.isnan(ind1["min_sat"])).sum())
    n_val_diff = int((np.abs(np.nan_to_num(sm_min) - np.nan_to_num(ind1["min_sat"])) > 1e-9).sum())
    d_val = float(np.nanmax(np.abs(np.nan_to_num(sm_min) - np.nan_to_num(ind1["min_sat"]))))
    n_sat_diff = int((sm_nsat != ind1["n_satisfied"]).sum())
    detail["margins"] = {"n_pst_eq_43": n_pst43, "legacy_reproduced": rep_ok,
                         "legacy_maxdiff_margin_c1": d_m1,
                         "strict_min_sat_nan_diff": n_nan_diff,
                         "strict_min_sat_value_diff": n_val_diff,
                         "strict_min_sat_maxdiff": d_val,
                         "strict_n_satisfied_diff": n_sat_diff}
    add("M03", "边界裕度",
        "phase3 历史 sample_margins.csv 的边界口径可与冻结 R0（pst>43）同时成立",
        f"按 phase3 原样（ddof=1 且 pst>=43 视为满足）复刻：margin_c1 max|diff|={d_m1:.3e}，"
        f"min_satisfied_margin 与 n_satisfied 完全一致={rep_ok}；"
        f"换成 R0 严格口径（pst>43）后：n_satisfied 分歧 {n_sat_diff} 条、"
        f"min_satisfied_margin 数值分歧 {n_val_diff} 条（max|diff|={d_val:.3f}）、NaN 模式分歧 {n_nan_diff} 条",
        "需修正",
        "phase3 scripts/run_c1.py:68-88（sat 用 m2>=0、sd 用 ddof=1）vs exp01 data.py:104-113（m2>0、ddof=0）",
        f"**实质性口径冲突**：phase3 把 pst==43（共 {n_pst43} 条）当作「C2 已满足」，"
        "而冻结 R0 是 pst>43，二者在边界带上不是同一组人。后果：历史 "
        "threshold_margin_analysis.csv 的 [0,0.1) 等边界层里混入了按 R0 判阴性的记录，"
        "「越接近边界越易漏」的结论在 pst==43 这一小段上不成立。"
        "exp01 的 m2>0 与 R0 一致，是本轮的正确修正；但两轮的 margin 列不可混用："
        "①exp01 的 m1/m2/m3 是原始分，phase3 的 margin_c* 是标准化值；"
        "②标准化 sd 的 ddof 从 1 变成 0（尺度差 sqrt(n/(n-1))≈1.0000348）；"
        "③满足条件的判定从 m2>=0 收紧为 m2>0。",
        severity="major")

    n_flip = int(((lab["y"] == 0) & (lab["pst"] == 43)).sum())
    add("M04", "边界裕度", "C2 边界从 pst>=43 放宽到 pst>43 会影响多少人（说明边界敏感度）",
        f"pst==43 的记录 {n_pst43} 条，其中当前按 R0 判为阴性的 {n_flip} 条 → "
        f"若误用 pst>=43 作标签，阳性数会从 6302 变成 {6302 + n_flip}",
        "可采信", "data_audit.md:77（记录的边界变体 6310）",
        f"与 data_audit.md 记录的「放宽 C2 为 PST>=43 → 6,310」完全吻合（6302+{n_flip}={6302 + n_flip}），"
        "说明历史文档的边界敏感度描述准确；冻结 R0 仍是 pst>43，本轮不得改用放宽口径。")

    # =====================================================================
    # 5. 统计工具单元对拍
    # =====================================================================
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(20261124)
    max_auc_diff, n_trial = 0.0, 0
    for _ in range(200):
        n = int(rng.integers(40, 300))
        sc = rng.integers(0, 5, size=n).astype(float)       # 强并列，贴近单题 0–4 分
        yb = rng.integers(0, 2, size=n)
        if yb.min() == yb.max():
            continue
        n_trial += 1
        max_auc_diff = max(max_auc_diff, abs(S.auc_score(sc, yb) - roc_auc_score(yb, sc)))
    add("T01", "统计工具", "stats.auc_score 与 sklearn.roc_auc_score 在强并列下一致（并列取平均秩）",
        f"{n_trial} 次随机（每例 0–4 强并列分数）max|diff| = {max_auc_diff:.3e}",
        "可采信" if max_auc_diff < 1e-12 else "blocker", "src/exp01/stats.py:75-83")

    sc = rng.integers(0, 5, size=400).astype(float)
    yb = rng.integers(0, 2, size=400).astype(bool)
    cd = S.cliffs_delta(sc[yb], sc[~yb])
    bp, bn = sc[yb][:, None], sc[~yb][None, :]
    brute = float((bp > bn).mean() - (bp < bn).mean())
    rel = abs(cd - (2 * S.auc_score(sc, yb) - 1))
    add("T02", "统计工具", "cliffs_delta == 2*AUC-1 == 暴力定义（并列计 0.5）",
        f"delta={cd:.6f}, 暴力={brute:.6f}, |delta-(2AUC-1)|={rel:.3e}",
        "可采信" if (abs(cd - brute) < 1e-12 and rel < 1e-12) else "blocker",
        "src/exp01/stats.py:65-72")

    def bh_ref(p):
        p = np.asarray(p, dtype=float)
        n = p.size
        order = np.argsort(p)
        q = np.empty(n)
        prev = 1.0
        for rank in range(n, 0, -1):
            idx = order[rank - 1]
            prev = min(prev, p[idx] * n / rank)
            q[idx] = prev
        return np.clip(q, 0, 1)

    pv = rng.random(300)
    d_bh = float(np.max(np.abs(S.bh_fdr(pv) - bh_ref(pv))))
    add("T03", "统计工具", "bh_fdr 与参考 BH 实现一致",
        f"300 个 p 值 max|diff| = {d_bh:.3e}", "可采信" if d_bh < 1e-12 else "blocker",
        "src/exp01/stats.py:150-159")

    q_nan = S.bh_fdr(np.concatenate([pv, [np.nan]]))
    n_finite = int(np.isfinite(q_nan).sum())
    add("T04", "统计工具", "bh_fdr 对含 NaN 的 p 值应有可预期行为（逐题扫描常出现 NaN）",
        f"输入 301 个 p（1 个 NaN）→ 输出有限值 {n_finite}/301（NaN 经 np.minimum.accumulate 传播到全体）",
        "需修正" if n_finite < 301 else "可采信", "src/exp01/stats.py:150-159",
        "只要有一个 NaN，倒数累积最小值会把全体 q 变成 NaN。EXP-01C/D 逐题扫描会遇到 NaN"
        "（某群体 AUC 未定义、组内单类等）。调用方须先过滤非有限 p 值，或在 bh_fdr 内部丢弃。",
        severity="major")

    lo, hi = S.wilson_ci(0, 100)
    lo2, hi2 = S.wilson_ci(84, 14371)
    add("T05", "统计工具", "wilson_ci 边界正确（k=0 下界为 0，区间包含点估计）",
        f"(0,100)=[{lo:.6f},{hi:.6f}]；(84,14371)=[{lo2:.6f},{hi2:.6f}]",
        "可采信" if (lo == 0.0 and hi2 > 84 / 14371 > lo2) else "blocker",
        "src/exp01/stats.py:162-169")

    cl = np.array(["a"] * 3 + ["b"] * 2 + ["c"] * 1)
    ok_struct = True
    srng = np.random.default_rng(0)
    for idx in S.cluster_bootstrap_indices(cl, srng, 20):
        for c in np.unique(cl):
            if int((cl[idx] == c).sum()) % int((cl == c).sum()) != 0:
                ok_struct = False
    add("T06", "统计工具", "cluster_bootstrap_indices 按整簇重抽样（簇成员整块出现）",
        f"20 轮抽样：{'全部满足整簇倍数' if ok_struct else '存在被拆散的簇'}",
        "可采信" if ok_struct else "blocker", "src/exp01/stats.py:23-33")

    v = np.concatenate([np.full(500, 0.0), np.full(30, 5.0), np.full(10, 20.0)])
    cc = np.concatenate([np.zeros(500), np.ones(30), np.full(10, 2)])
    rc = S.cluster_bootstrap_ci(cc, lambda idx: float(v[idx].mean()), n_boot=400, seed=7)
    ri = S.bootstrap_mean_ci(v, n_boot=400, seed=7)
    wc, wi = rc["hi"] - rc["lo"], ri["hi"] - ri["lo"]
    add("T07", "统计工具", "重复模式数据上聚类 CI 应宽于 iid CI（iid 会虚高精度）",
        f"聚类 CI 宽 {wc:.4f} vs iid CI 宽 {wi:.4f}（比值 {wc / wi:.2f}）",
        "可采信" if wc > wi else "需修正", "src/exp01/stats.py:23-59 与 :172-181",
        "bootstrap_mean_ci 不做聚类，只能用于无重复模式的量。A 组报群体均值 CI 必须用 "
        "cluster_bootstrap_ci（spec §3.2）。")

    a1 = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    b1 = np.array([0.9, 0.1, 0.2, 0.3, 0.4, 0.5])
    S.rank_agreement(a1, b1, k=3)
    add("T08", "统计工具", "rank_agreement 的 top-k 在并列值下有明确 tie-break 规则",
        f"a 有 4 个并列 0.5 时 top3 取 {np.argsort(-a1)[:3].tolist()}（argsort 稳定 → 退化为最小题号序）",
        "需修正", "src/exp01/stats.py:140-141",
        "并列时 top-k 由题号顺序而非数据决定；单题 0–4 分极易完全同分，"
        "C 组的 c_rank_by_group / c_coverage / c_specialist_items 会因此在并列处任意（但可复现）。"
        "必须在 SUMMARY 报并列题数，并显式声明 tie-break 规则。",
        severity="minor")

    xs, ys2, zs = rng.integers(0, 2, 1000), rng.integers(0, 2, 1000), rng.integers(0, 50, 1000)
    add("T09", "统计工具", "conditional_mi 对小样本条件层的丢弃行为需被知晓",
        f"I(X;Y|Z)={S.conditional_mi(xs, ys2, zs):.6f}（实现跳过 <5 条的条件层且不重归一权重）",
        "需修正", "src/exp01/stats.py:102-115",
        "跳过层后 Σw<1，只能当 I 的下界近似。D 组控制变量应选层数少、每层样本足的变量"
        "（如按因子/群体分层），否则会系统性低估条件依赖。",
        severity="minor")

    # =====================================================================
    # 6. 历史一致性
    # =====================================================================
    plan = {"somatisation": 2, "obsessive": 2, "relationship": 2, "depression": 3,
            "anxiety": 2, "Hostility": 1, "Terrorism": 1, "paranoia": 1, "Psychotic": 2}
    w1 = np.zeros(90, dtype=np.int8)
    for name, k in plan.items():
        for it in FACTOR_ITEMS_INDEP[name][:k]:
            w1[it - 1] = 4
    w1[18] = w1[43] = 3                     # S19、S44 两个附加题
    w4 = np.zeros(90, dtype=np.int8)
    for items in FACTOR_ITEMS_INDEP.values():
        for it in items[:-1]:
            w4[it - 1] = 1
    wit = independent_labels(np.vstack([w1, w4]))
    add("H01", "历史一致性", "「仅 C1 = 0 人」与数据一致，且 G1 在规则上可达（非规则禁止）",
        f"实测 G1={counts[1]}；构造见证卷 → total={int(wit['total'][0])}, pst={int(wit['pst'][0])}, "
        f"max_fac={wit['max_factor_mean'][0]:.3f} → (c1,c2,c3)="
        f"({int(wit['c1'][0])},{int(wit['c2'][0])},{int(wit['c3'][0])}) = G{int(wit['group'][0])}",
        "可采信" if (counts[1] == 0 and int(wit["group"][0]) == 1) else "blocker",
        "data_audit.md §7 / C0_HETEROGENEITY_REPORT.md §1.1")
    add("H02", "历史一致性", "G4（C1+C2 无 C3）同样规则可达但观测为 0",
        f"实测 G4={counts[4]}；构造见证卷 → total={int(wit['total'][1])}, "
        f"pst={int(wit['pst'][1])}, max_fac={wit['max_factor_mean'][1]:.3f} → G{int(wit['group'][1])}",
        "可采信" if (counts[4] == 0 and int(wit["group"][1]) == 4) else "blocker",
        "C0_HETEROGENEITY_REPORT.md:54")

    add("H03", "历史一致性", "「726 份全零答卷」= total==0 的记录数，与 split_manifest 的 n_all_zero 一致",
        f"total==0 共 {int(zero.sum())} 份（{zero.mean() * 100:.2f}%），全在 train，全部为阴性",
        "可采信" if int(zero.sum()) == 726 else "blocker",
        "data_audit.md:49 / README.md:100")

    smg = pd.read_csv(P3_OUT / "subgroup_metrics.csv")
    sub0 = smg[(smg["seed"] == E.SPLIT_SEED) & (smg["method"] == "fixed_short_l1")]
    test_counts = {f"G{g}": int(((lab["group"] == g) & (split_indep == "test")).sum())
                   for g in range(8)}
    mism_hist = [f"{r['subgroup']}: 历史 N={int(r['N'])} vs 测试集 {test_counts[str(r['subgroup'])]}"
                 for _, r in sub0.drop_duplicates("subgroup").iterrows()
                 if str(r["subgroup"]) in test_counts and int(r["N"]) != test_counts[str(r["subgroup"])]]
    add("H04", "历史一致性", "「测试集已被历史使用」可核实：历史结果表的 N 等于测试集分组计数",
        ("全部吻合：" + ", ".join(f"{k}={v}" for k, v in test_counts.items()))
        if not mism_hist else "; ".join(mism_hist),
        "可采信" if not mism_hist else "blocker",
        "phase3_positive_heterogeneity/outputs/subgroup_metrics.csv（seed=20261021, method=fixed_short_l1）")

    # =====================================================================
    # 7. 泄漏预检清单（供第二批）
    # =====================================================================
    checklist = [
        ("X01", "y/c1/c2/c3/group/total/pst/factor_means/max_factor_mean/margins 只能作标签或评估量，不得进入任何特征矩阵"),
        ("X02", "所有拟合量必须 train-only：scaler、分位数、单题 AUC 排序、greedy 题序、EIG 先验、校准器；val 只用于选阈值/操作点"),
        ("X03", "不得用 val 或 test 选超参/阈值/题序/最佳题量；test 只允许 Lead 汇总时一次性读取"),
        ("X04", "划分必须来自 data.get_dataset(seed) 或 p3c.data.frozen_split；记录级随机划分只能作泄漏对照并显式标注"),
        ("X05", "所有 CI 必须按 pattern_hash 聚类重抽样；iid bootstrap 只能出现在反例/对照中"),
        ("X06", "compute_margins 用全样本（含 test）标准差做尺度：描述性可用，一旦当特征或阈值即构成全样本标准化泄漏"),
        ("X07", "pattern_hash / pattern_group_size 是全体派生量（含跨集合计数信息），不得作为特征"),
        ("X08", "bh_fdr 遇 NaN 会整体失效：逐题扫描必须先过滤非有限 p 值并在 SUMMARY 报过滤条数"),
        ("X09", "top-K 与排序在并列值下必须报并列题数并声明 tie-break 规则"),
        ("X10", "4 个划分种子的稳定性检验必须每次在对应 train 上重新拟合，不得复用主种子的拟合结果"),
        ("X11", "EXP-01E 掩码必须同时满足：未答=NaN、已答 0 分=0.0、模型输入只含已答题、打乱未答题后预测逐位不变"),
        ("X12", "group 标签由规则确定性生成；不得用模型概率反推 group 做分层评估（循环论证）"),
        ("X13", "多层扫描（群体×题×题量×模型）须预注册主检验 + 族内 FDR，并保留阴性结果"),
        ("X14", "任何「看起来很好」的结果必须同时报告最可能的替代解释（泄漏/规则定义/小样本/多重比较）与排除尝试（spec §5）"),
        ("X15", "不得把 exp01 的 m1_total/m2_pst/m3_factor（原始分）与 phase3 的 margin_c*（标准化值）直接比较"),
        ("X16", "群体级分析必须报 n 与 300/80 门槛结论；n<80 仅报计数（spec §3.5）"),
        ("X17", "规则直接定义的差异（如 C3 组必有某因子均分≥1）不得当作统计发现（spec §3.6）"),
    ]
    for cid, txt in checklist:
        add(cid, "泄漏清单", txt, "—（清单项，待第二批逐条核对）", "清单项",
            "EXPERIMENT_SPEC_EXP01.md §3+§5；实测依据见本表 M02/M03/T04/T08/T09")

    # =====================================================================
    # 8. 落盘
    # =====================================================================
    out_csv = OUT_DIR / "audit_checks_part1.csv"
    pd.DataFrame(ROWS).to_csv(out_csv, index=False, encoding="utf-8")
    detail["tally"] = pd.Series([r["verdict"] for r in ROWS]).value_counts().to_dict()
    detail["severity"] = pd.Series([r["severity"] for r in ROWS]).value_counts().to_dict()
    detail["findings"] = [{"check_id": r["check_id"], "verdict": r["verdict"],
                           "severity": r["severity"], "measured": r["measured"]}
                          for r in ROWS if r["verdict"] in ("需修正", "blocker")]
    detail["counts"] = counts
    detail["split_counts"] = cnt
    detail["split_positive"] = pos
    detail["group_by_split_recomputed"] = {
        f"G{g}": {s: int(((lab["group"] == g) & (split_indep == s)).sum())
                  for s in ("train", "val", "test")} for g in range(8)}
    (OUT_DIR / "part1_detail.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n--- 汇总 ---")
    print(json.dumps(detail["tally"], ensure_ascii=False))
    print(f"写入 {out_csv}")
    print(f"写入 {OUT_DIR / 'part1_detail.json'}")
    return 0 if not any(r["verdict"] == "blocker" for r in ROWS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
