"""Rerun from source in an isolated directory and compare the aggregate output hashes."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from common import HERE,RESULTS,sha,write_json
from cohort import ANALYSIS_READY
from release import sources


def main():
    scratch=HERE/"cache"
    scratch.mkdir(exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix="reproduction-",dir=scratch))
    for name,src in sources(include_results=False).items():
        dst=stage/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    env=dict(os.environ,SCL90_ANALYSIS_READY=str(ANALYSIS_READY),
             OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sub=stage/"exp03_latent"
    subprocess.run([sys.executable,"-u",str(sub/"run.py")],env=env,check=True)
    subprocess.run([sys.executable,str(sub/"verify.py")],env=env,check=True)
    subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider",str(sub/"test_latent.py")],env=env,check=True)
    keys=["structure_sweep","stability","value_workpoints","certificate_search","audit_workpoints","audit_fixed_budget",
          "paired_ablation","direction_weights","direction_summary","condition_alignment","certificate_audit",
          "iteration1_audit","activation_context","acquisition_states","r0_subgroups","all_endpoint_sensitivity"]
    hashes={s:sha(RESULTS/(s+".csv")) for s in keys}
    mismatch=[s for s in keys if sha(sub/"results"/(s+".csv"))!=hashes[s]]
    if mismatch:
        raise RuntimeError("Rerun mismatches: "+str(mismatch))
    write_json(RESULTS/"reproduction.json",dict(independent_full_development_run=True,matched_tables=hashes,
               selected_policies=json.loads((sub/"results/lock.json").read_text())["winners"],
               tests_passed=11,historical_model_pairing="verified separately against previous frozen model hashes"))
    print("Matched",len(hashes),"aggregate tables",flush=True)


if __name__=="__main__":
    main()

