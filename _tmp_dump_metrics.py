import csv
from pathlib import Path

root = Path("exp01_revision/outputs/r2")
rows = list(csv.DictReader(open(root / "r2_multiclass_metrics.csv", encoding="utf-8")))
print(f"{'K':>3} {'pooling':<18} {'acc_within_positive':>20} {'sd':>9} {'lo':>8} {'hi':>8}")
for r in rows:
    if r["order"] != "random" or r["budget"] not in ("5", "10", "20", "40"):
        continue
    print(f"{r['budget']:>3} {r['pooling']:<18} "
          f"{float(r['acc_within_positive']):20.6f} "
          f"{float(r['acc_within_positive_sd_across_repeats']):9.6f} "
          f"{float(r['acc_within_positive_lo']):8.4f} {float(r['acc_within_positive_hi']):8.4f}")
print()
p = root / "r2_pooling_contrast.csv"
if p.exists():
    rows2 = list(csv.DictReader(open(p, encoding="utf-8")))
    print("r2_pooling_contrast.csv cols:", list(rows2[0].keys()))
    for r in rows2:
        if r.get("order") == "random" and r.get("metric") == "acc_within_positive":
            print({k: r[k] for k in list(r)[:12]})
