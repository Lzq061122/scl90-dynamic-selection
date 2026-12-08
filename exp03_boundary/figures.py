"""Publication figures compiled solely from public aggregate tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from cohort import HERE, OUT

def main():
    folder=HERE/"figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"font.size":10,
        "axes.labelcolor":"#25343b","xtick.color":"#43545d","ytick.color":"#43545d","axes.edgecolor":"#93a6ab"})
    f=pd.read_csv(OUT/"workpoints_test.csv")
    fig,ax=plt.subplots(figsize=(8.55,3.85),layout="constrained")
    f=f[(f.recall>=.95)&(f.specificity>=.90)].drop_duplicates(["route","items","recall","specificity","boundary_recall"])
    for route,col,style,label in [("data","#375d99","o","纯数据驱动"),("rule","#068477","D","规则知情")]:
        sub=f[f.route==route]
        ax.scatter(sub["items"],sub.boundary_recall,s=23,c=col,alpha=.55,marker=style,edgecolors="white",linewidths=.35,label=label)
    examples=[("latent_conf","primary","纯数据主点",(11,-24)),("rule_asym","strict","严格工作点",(11,-16)),
              ("witness_exact","primary","逐题规则证书",(-63,-19))]
    full=pd.read_csv(OUT/"workpoints_test.csv")
    for arm,target,label,offset in examples:
        r=full[(full.arm==arm)&(full.target==target)].iloc[0]
        ax.annotate(label,(r["items"],r.boundary_recall),xytext=offset,textcoords="offset points",fontsize=9,
            color="#1b3437",arrowprops={"arrowstyle":"-","color":"#5e7475","lw":.8})
    ax.axhline(.9,color="#b77a30",ls="--",lw=1,label="临界召回主门槛")
    ax.set(xlabel="平均答题数量（题）",ylabel="临界阳性召回率",xlim=(3,70),ylim=(.72,1.015))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis="y",color="#dfe7e6",lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right",ncol=3,fontsize=8,frameon=False)
    fig.savefig(folder/"frontier.png",dpi=200,bbox_inches="tight");plt.close(fig)

    pairs=pd.read_csv(OUT/"paired_test.csv")
    cases=[("rule_asym","guard_asym","strict","frozen_route_reference","严格工作点：风险模型对受保护基线"),
           ("rule_asym","guard_asym","primary","frozen_route_reference","主工作点：风险模型对受保护基线"),
           ("witness_exact","certificate","primary","separately_tuned_ablation","全程规则证书：动态对固定题序"),
           ("tail12_adaptive","tail12_fixed","primary","identical_stop_thresholds","前 12 题后按证书继续：动态对固定"),
           ("risk_q","risk_static","primary","identical_stop_thresholds","纯数据拟合 Q 对固定题序"),
           ("latent_conf","legacy_conf","primary","frozen_route_reference","纯数据主点对线性基线")]
    fig,ax=plt.subplots(figsize=(8.55,3.65),layout="constrained")
    labels=[]
    for i,(arm,ref,target,comp,lab) in enumerate(cases):
        r=pairs[(pairs.arm==arm)&(pairs.reference==ref)&(pairs.target==target)&(pairs.comparison==comp)&(pairs.metric=="items")].iloc[0]
        color="#107b70" if r.high95<0 else "#465d82"
        ax.errorbar(r.difference,i,xerr=[[r.difference-r.low95],[r.high95-r.difference]],fmt="o",color=color,capsize=3,lw=1.6,ms=5)
        labels.append(lab)
    ax.axvline(0,color="#8a989c",lw=1)
    ax.set_yticks(np.arange(len(labels)),labels,fontsize=9)
    ax.invert_yaxis();ax.set_xlabel("平均题量配对差（新方法减对照，题）");ax.grid(axis="x",color="#e2e7e8",lw=.6)
    fig.savefig(folder/"paired_items.png",dpi=200,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":
    main()

