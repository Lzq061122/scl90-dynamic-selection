"""Reproduce in a separate checkout. Requires the authorized original CSV for training."""
from pathlib import Path
import subprocess
import sys
import json
import pandas as pd
from common import HERE,RESULTS,TARGETS,write_json
from gates import pick,freeze_winner


def run(script):
    subprocess.run([sys.executable,str(HERE/(script+".py"))],check=True)


if __name__=="__main__":
    for script in ("structure","certificate","develop"):
        run(script)
    # The first-round historical lock ships with the experiment. Reconstruct its parameters
    # from the nested second-round grid when starting in a new empty output directory.
    if not (RESULTS/"iteration1_lock.json").exists():
        grid=pd.read_csv(RESULTS/"value_grid.csv.gz")
        gates=[pick(group,t) for _,group in grid[grid.judge==.5].groupby("arm",sort=False) for t in TARGETS]
        write_json(RESULTS/"iteration1_lock.json",dict(workpoints=gates,
                   winners={t:freeze_winner(gates,t) for t in TARGETS},reconstructed=True))
    for script in ("audit","sensitivity"):
        run(script)

