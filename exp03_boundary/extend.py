"""Fit the second development iteration before any EXP-03 test evaluation."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import joblib
from threadpoolctl import threadpool_limits
from cohort import PRIVATE, load_roles, read_order
from extension import WitnessPolicy, fit_surface

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rows = load_roles(["fit","risk"])
        order = read_order()
        surf, recal = fit_surface(rows["fit"],rows["risk"],order)
        router = WitnessPolicy(rows["fit"], order)
        joblib.dump((surf,recal,router),PRIVATE/"extension.joblib",compress=1)
        print("Learned surface and certificate router fitted",flush=True)

