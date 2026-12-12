"""Figures contrasting physical modes, section distances and contiguous holdouts."""
from figures import (configure,plt,np,pd,TEAL,INK,ORANGE,PAL,save,read,SHORT,CODES,SEQUENTIAL)
from data import ROOT


def sources():
    m=pd.read_csv(ROOT/"method_review/tables/matched_inputs.csv")
    far=read("spatial_features").query("width==1 and model=='far6'").set_index("feature")
    comparison=m.pivot(index="target",columns="model",values="q2").loc[CODES]
    comparison["far6"]=far.q2
    order=comparison.same_feature.sort_values(ascending=False).index
    p=comparison.loc[order,["same_feature","far6","same_section"]]*100
    fig,ax=plt.subplots(figsize=(8.9,3.65),layout="constrained")
    ax.imshow(p.values,cmap=SEQUENTIAL,vmin=0,vmax=100,aspect="auto")
    ax.set(yticks=range(7),yticklabels=[SHORT[CODES.index(f)] for f in order],
           xticks=range(3),xticklabels=["同项最近六处","同项最远六处","同一截面其他六项"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=7,labelsize=11)
    for j in range(3):
        for i in range(7):
            value=p.iloc[i,j]
            ax.text(j,i,f"{value:.1f}%",color="white" if value>62 else INK,ha="center",
                    va="center",fontsize=11,weight="bold")
    for x in [.5,1.5]:
        ax.axvline(x,color="white",lw=3)
    for y in np.arange(.5,6,1):
        ax.axhline(y,color="white",lw=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig,"six_inputs")


def gaps():
    s=read("spatial_summary")
    g=read("root_gap_summary").query("task=='omit' and scenario=='repeated'").sort_values("index")
    fig,(left,right)=plt.subplots(1,2,figsize=(10.3,3.78),layout="constrained")
    for code,label,col,symbol in [("H5_to_H9","中部 H5 至 H9",TEAL,"o"),
                                  ("H1_H13","两端 H1 与 H13",ORANGE,"s")]:
        y=s[(s.model=="near6")&(s.region==code)].sort_values("width")
        left.plot(y.width,100*y.q2,c=col,marker=symbol,label=label,lw=2.4)
        for _,row in y.iterrows():
            left.annotate(f"{100*row.q2:.1f}",(row.width,100*row.q2),xytext=(0,7 if col==TEAL else -15),
                          textcoords="offset points",ha="center",color=col,fontsize=9)
    left.set(title="连续遮蔽时，端部误差增大更快",xlabel="每次隐藏的连续截面数",
             ylabel="留出平方误差降幅 Q²（%）",xticks=[1,3,5,7],xlim=(.5,7.5),ylim=(0,108))
    left.legend(loc="lower left",fontsize=9)
    bars=right.bar(g["index"],100*g.q2,width=.63,color=[ORANGE]+[PAL[1]]*6)
    right.bar_label(bars,fmt="%.1f",fontsize=9,padding=3)
    right.set(title="估计 H1 弦长时，移除 H2 影响最大",xlabel="从 H2 至 H8 中移除的截面",
              xticks=g["index"],xticklabels=[f"H{n}" for n in g["index"]],
              ylabel="留出平方误差降幅 Q²（%）",ylim=(0,108))
    for ax in (left,right):
        ax.grid(axis="y",color="#E0E9E9")
    save(fig,"spatial_gaps")


def physical_modes():
    s=pd.read_csv(ROOT/"method_review/tables/direction_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.85),layout="constrained")
    for q,ax in enumerate(axes,1):
        d=s[s.component==q].set_index("field")
        features=["RLE","RTE","TMAX","CHORD"] if q==1 else ["ANGLE"]
        h=np.arange(1,14)
        ax.axhline(0,color="#91A2AD",lw=.8)
        for f in features:
            y=d.loc[[f"{f}_H{i}" for i in h]]
            ax.plot(h,y["median"],c=PAL[CODES.index(f)],lw=2,marker="o",ms=3,
                    label=SHORT[CODES.index(f)] if q==1 else "安装角中位变化量")
            if q==2:
                ax.fill_between(h,y["min"],y["max"],color="#C6D8E5",label="25 个训练折的范围")
        ax.set(xticks=[1,4,7,10,13],xticklabels=["H1","H4","H7","H10","H13"],xlim=(1,13),
               title=f"PC{q} 增加一个标准差",ylabel="偏差变化量（mm）" if q==1 else "安装角偏差变化量（°）")
        ax.grid(axis="y",color="#E0E9E9")
        ax.legend(ncol=2,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.12))
    save(fig,"physical_modes")


def make_spatial_figures():
    configure()
    sources()
    gaps()
    physical_modes()
