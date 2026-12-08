"""Draw paper figures from aggregate tables only."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from common import HERE, RESULTS, TARGETS, METRICS

F = HERE/"figures"
F.mkdir(exist_ok=True)
labels = {"somatisation":"躯体化","obsessive":"强迫症状","relationship":"人际敏感","depression":"抑郁",
          "anxiety":"焦虑","Hostility":"敌对","Terrorism":"恐怖","paranoia":"偏执","Psychotic":"精神病性"}
for family in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
    if family in {x.name for x in fontManager.ttflist}:
        plt.rcParams["font.family"]=family
        break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"white","axes.spines.top":False,
                     "axes.spines.right":False,"font.size":11,"savefig.bbox":"tight"})


def alignment():
    tab=pd.read_csv(RESULTS/"condition_alignment.csv").pivot(index="direction",columns="condition",values="partial_spearman")
    raw=tab[list(labels)].to_numpy()
    fig,ax=plt.subplots(figsize=(9,3.5),layout="constrained")
    cmap=plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e7e9e8")
    im=ax.imshow(raw,aspect="auto",cmap=cmap,vmin=-1,vmax=1)
    for i,j in np.ndindex(raw.shape):
        x=raw[i,j]
        text=f"{x:.2f}" if np.isfinite(x) else "—"
        ax.text(j,i,text,ha="center",va="center",fontsize=9,color="white" if abs(x)>.6 else "#25323c")
    ax.set_xticks(range(len(labels)),list(labels.values()))
    ax.set_yticks(range(len(raw)),[f"方向 {i+1}" for i in range(len(raw))])
    ax.tick_params(length=0)
    fig.colorbar(im,ax=ax,pad=.025,shrink=.82,label="偏秩相关")
    fig.savefig(F/"direction_alignment.png",dpi=175)
    plt.close(fig)


def performance():
    d=pd.read_csv(RESULTS/"value_grid.csv.gz")
    audit=pd.read_csv(RESULTS/"audit_workpoints.csv")
    arms={"latent_static_bound":("固定题序","#858585"),"latent_adaptive_bound":("局部不确定性","#007a72"),
          "latent_router_bound":("学习切换","#bf512e"),"latent_global":("全局方向混合","#446c9d")}
    fig,axs=plt.subplots(1,2,figsize=(9.3,3.5),sharey=True,layout="constrained")
    for ax,(target,tau) in zip(axs,TARGETS.items()):
        ax.axhspan(0,7,color="#e3f3ed")
        ax.axhline(0,color="#586a63",lw=.9,ls="--")
        for name,(label,color) in arms.items():
            s=d[d.arm==name].copy()
            s["margin"]=(s[["lower_"+m for m in METRICS]].to_numpy()-tau).min(1)*100
            envelope=s.groupby("items").margin.max().sort_index().cummax()
            ax.plot(envelope.index,envelope.values,color=color,lw=1.4,label=label)
            pt=audit[(audit.arm==name)&(audit.target==target)].iloc[0]
            v=min(pt["lower_"+m]-b for m,b in zip(METRICS,tau))*100
            ax.scatter(pt["items"],v,marker="D",s=34,edgecolors="white",linewidths=.6,color=color,zorder=4)
        ax.set_xlim(5,45)
        ax.set_ylim(-12,6)
        ax.set_xlabel("平均题数（题）")
        ax.set_title("主目标 95 / 90 / 90" if target=="primary" else "严格目标 97 / 95 / 90",fontsize=11)
        ax.grid(axis="y",alpha=.18)
    axs[0].set_ylabel("最紧置信下限高于门槛的幅度（百分点）")
    handles,names=axs[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside lower center",ncol=4,frameon=False,fontsize=9)
    fig.savefig(F/"performance.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    alignment()
    performance()

