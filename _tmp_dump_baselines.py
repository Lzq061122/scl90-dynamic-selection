import csv
from pathlib import Path

root = Path("exp01_revision/outputs/r2")
rows = list(csv.DictReader(open(root / "r2_baselines.csv", encoding="utf-8")))
print("baselines:", sorted({r["baseline"] for r in rows}))
print("budgets:", sorted({r["budget"] for r in rows}, key=int))
print()
print(f"{'K':>3} {'baseline':<34} {'acc':>7} {'lo':>7} {'hi':>7} {'model':>7} {'diff':>7}  scope / ceiling")
for r in rows:
    if r["order"] != "random":
        continue
    print(f"{r['budget']:>3} {r['baseline']:<34} {float(r['acc_within_positive']):7.4f} "
          f"{float(r['acc_lo']):7.4f} {float(r['acc_hi']):7.4f} {float(r['model_acc_same_idx']):7.4f} "
          f"{float(r['diff_model_minus_baseline']):+7.4f}  {r['info_scope']} | "
          f"{r['posthoc_ceiling_totalK_bins']}")
