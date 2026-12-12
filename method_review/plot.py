"""Render the matched, six-predictor out-of-fold comparison."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"src"))
from figures import configure, plt, TEAL, INK, ORANGE, SHORT, CODES


def draw():
    configure()
    data=pd.read_csv(HERE/"tables/matched_inputs.csv")
    p=data.pivot(index="target",columns="model",values="q2").loc[CODES]*100
    p.index=SHORT
    p=p.sort_values("same_feature",ascending=False)
    y=np.arange(len(p))
    fig,ax=plt.subplots(figsize=(10.5,4.65),layout="constrained")
    ax.hlines(y,p.same_section,p.same_feature,color="#C8D8D9",lw=3,zorder=1)
    for column,color,delta,align,marker,lab in [
        ("same_section",ORANGE,-2,"right","s","同一截面，另外六项指标"),
        ("same_feature",TEAL,2,"left","o","同一指标，最近六个截面")]:
        ax.scatter(p[column],y,color=color,s=64,marker=marker,label=lab,zorder=3)
        for a,b in zip(p[column],y):
            ax.text(a+delta,b,f"{a:.1f}%",color=color,ha=align,va="center",fontsize=10.5)
    ax.set(xlim=(-8,109),ylim=(len(p)-.5,-.65),xticks=np.arange(0,101,20),yticks=y,yticklabels=p.index,
           xlabel="相对训练均值的留出平方误差降幅 Q²（%）")
    ax.grid(axis="x",color="#DFE7E7",lw=.6)
    ax.tick_params(axis="y",length=0,pad=5,labelsize=11)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left",ncol=2,bbox_to_anchor=(0,1.015),fontsize=11,handletextpad=.35)
    fig.suptitle("同样用六个读数估计一项偏差，信息来自哪里？",fontsize=16,
                 fontweight="bold",color=INK,x=.015,ha="left")
    fig.savefig(HERE/"matched_inputs.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
