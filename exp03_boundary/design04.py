"""Exact one-sided binomial planning for a future external validation cohort."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from cohort import OUT

def main():
    n = np.arange(1,12001)
    rows = []
    for name,p0,p1 in [("overall_recall",.97,.992),("specificity",.95,.965),("boundary_recall",.90,.95)]:
        critical = binom.isf(.05/6,n,p0).astype(int)+1
        power = binom.sf(critical-1,n,p1)
        # Discreteness can reduce power at the next n. Require robustness for 100 consecutive sizes.
        adequate = np.convolve((power>=.9).astype(int),np.ones(100,int),"valid")==100
        i = np.flatnonzero(adequate)[0]
        rows.append(dict(endpoint=name,threshold=p0,assumed_rate=p1,n_evaluable=int(n[i]),
                         required_successes=int(critical[i]),power=float(power[i]),alpha=.05/6))
    pd.DataFrame(rows).to_csv(OUT/"exp04_sample_size.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=="__main__":
    main()

