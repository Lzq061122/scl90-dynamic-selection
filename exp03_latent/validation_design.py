"""Conditional event quotas for a prospective, single-primary, R0 agreement study."""
import numpy as np
from scipy.stats import binom
from common import save_table


def main():
    rows=[]
    for metric,null,alternative in (("recall",.95,.98),("specificity",.90,.93),("boundary_recall",.90,.95)):
        n=np.arange(20,20001)
        alpha=.05/3
        critical=binom.isf(alpha,n,null).astype(int)+1
        power=binom.sf(critical-1,n,alternative)
        # Protect against the small nonmonotone steps of an exact discrete test.
        last=np.where(power<1-.1/3)[0][-1]
        quota=int(np.ceil(n[last+1]/25)*25)
        i=quota-20
        rows.append(dict(endpoint=metric,target=null,planning_rate=alternative,alpha=alpha,quota=quota,
                         critical_successes=int(critical[i]),power_at_quota=float(power[i]),
                         minimum_power_through_20000=float(power[i:].min())))
    save_table("prospective_quotas",rows)


if __name__=="__main__":
    main()

