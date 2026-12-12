"""Generate the scientific figures from the saved tables (no model refitting)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from data import CODES, FEATURES, FIGURES, R_PRIMARY, SECTIONS, TABLES


INK, TEAL, ORANGE = "#173348", "#007F79", "#B95427"
PAL = [TEAL, "#4271A1", "#8A657E", ORANGE, "#718145", "#B37F15", "#334B68"]
SHORT = ["前缘半径", "后缘半径", "最大厚度", "弦长", "压力面", "吸力面", "安装角"]
DIVERGING = LinearSegmentedColormap.from_list("signed", ["#286690","#F7F7F0","#AD492E"])
SEQUENTIAL = LinearSegmentedColormap.from_list("use", ["#F4F6ED","#A8D0C2","#388B84","#145361"])


def configure():
    choices = [os.environ.get("BLADE_PLOT_FONT",""), "Microsoft YaHei", "Noto Sans CJK SC",
               "Noto Sans SC","Source Han Sans SC","SimHei","PingFang SC","FandolHei"]
    available = set(font_manager.get_font_names())
    family = next((f for f in choices if f in available), None)
    if family is None:
        raise RuntimeError("Install a Chinese sans-serif font and set BLADE_PLOT_FONT to its family name.")
    plt.rcParams.update({"font.family":family,"font.size":10,"axes.labelcolor":INK,"text.color":INK,
                         "axes.edgecolor":"#82929A","axes.titleweight":"bold","axes.titlecolor":INK,
                         "axes.spines.top":False,"axes.spines.right":False,"xtick.color":INK,"ytick.color":INK,
                         "axes.unicode_minus":False,"pdf.fonttype":42,"axes.axisbelow":True,
                         "legend.frameon":False,"figure.facecolor":"white","savefig.facecolor":"white"})


def save(fig, name):
    FIGURES.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=.12,
                metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(FIGURES / f"{name}.png",bbox_inches="tight",pad_inches=.12,dpi=175)
    plt.close(fig)


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def profiles_and_sd(profile):
    fig, axes = plt.subplots(2,4,figsize=(12.1,5.6),layout="constrained")
    for ax, f in zip(axes.flat, FEATURES):
        frame = profile[profile.feature == f.code].sort_values("section")
        h = frame.section
        ax.fill_between(h,frame.q05,frame.q95,color="#C9E4DF")
        ax.plot(h,frame["mean"],color=TEAL,lw=2)
        ax.plot(h,frame["median"],color=INK,lw=1.15,ls="--")
        for limit in [f.lower,f.upper]:
            ax.axhline(limit,lw=.85,color=ORANGE,ls=":")
        if f.lower<0:
            ax.axhline(0,color="#9DA8AA",lw=.7)
        ax.set(title=f"{f.chinese}（{f.unit}）",xticks=[1,4,7,10,13],xlim=(1,13))
        ax.grid(axis="y",color="#E1E9E7",lw=.6)
    axes[1,3].axis("off")
    handles = [Line2D([],[],color=TEAL,lw=2,label="均值"),Line2D([],[],color=INK,ls="--",label="中位数"),
               Patch(color="#C9E4DF",label="第 5 至 95 百分位"),
               Line2D([],[],color=ORANGE,ls=":",label="图样公差边界（论文表 1）")]
    axes[1,3].legend(handles=handles,loc="center left",fontsize=10)
    fig.supxlabel("叶高截面序号（H1 近叶根，H13 近叶尖）")
    save(fig,"section_profiles")

    fig, ax = plt.subplots(figsize=(9.3,3.6),layout="constrained")
    for f, label, color in zip(FEATURES,SHORT,PAL):
        frame = profile[profile.feature == f.code]
        ax.plot(frame.section,100*frame.sd/f.upper,label=label,color=color,lw=2)
    ax.set(xlabel="叶高截面",ylabel="样本标准差 / 对应上限（%）",xticks=SECTIONS,
           xticklabels=[f"H{s}" for s in SECTIONS],xlim=(1,13),ylim=(0,None))
    ax.legend(ncol=4,loc="upper right")
    ax.grid(axis="y",color="#DBE5E3")
    save(fig,"section_dispersion")


def correlation():
    arr = read("correlation").set_index("field").values
    fig, ax = plt.subplots(figsize=(6.5,5.45),layout="constrained")
    im = ax.imshow(arr,vmin=-1,vmax=1,cmap=DIVERGING,interpolation="nearest")
    mid = np.arange(7)*13+6
    ax.set(xticks=mid,xticklabels=SHORT,yticks=mid,yticklabels=SHORT)
    ax.tick_params(axis="x",labelrotation=25)
    ax.set_xlabel("每个指标块内按 H1 至 H13 排列")
    for x in np.arange(1,7)*13-.5:
        ax.axhline(x,color="white",lw=.7)
        ax.axvline(x,color="white",lw=.7)
    fig.colorbar(im,ax=ax,shrink=.8,label="跨叶片 Pearson 相关系数")
    save(fig,"correlation")


def variance_and_loadings():
    ev = read("pca_variance")
    n = np.arange(1, len(ev)+1)
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.55),layout="constrained")
    ax = axes[0]
    m = 16
    ax.plot(n[:m],ev.eigenvalue[:m],"-o",c=TEAL,ms=3,label="实测特征值")
    ax.plot(n[:m],ev.permutation_eigenvalue_p95[:m],"--",c=ORANGE,label="独立列置换的第 95 百分位")
    ax.set(xlabel="主成分序号", ylabel="特征值",xticks=[1,4,8,12,16],ylim=(0,None))
    ax.legend(fontsize=9)
    ax = axes[1]
    ax.plot(n[:30],100*ev.cumulative[:30],color=TEAL,lw=2)
    for i,dy in [(4,-4),(9,-4),(17,-4),(26,-4)]:
        val = 100*ev.cumulative.iloc[i-1]
        ax.scatter(i,val,c=ORANGE,s=23,zorder=4)
        ax.annotate(f"{i} 维  {val:.1f}%",(i,val),xytext=(3,dy-9),textcoords="offset points",fontsize=8)
    ax.set(xlabel="保留主成分数",ylabel="累计解释方差（%）",ylim=(20,102),xlim=(1,31))
    for ax in axes:
        ax.grid(axis="y",color="#DBE5E3")
    save(fig,"pca_variance")

    load = read("pca_coefficients")
    fig, axes = plt.subplots(2,2,figsize=(10,5.5),layout="constrained")
    vmax = np.max(np.abs(load.iloc[:,1:5].values))
    for i, ax in enumerate(axes.flat,1):
        a = load[f"PC{i}"].values.reshape(7,13)
        im = ax.imshow(a,vmin=-vmax,vmax=vmax,cmap=DIVERGING,aspect="auto",interpolation="nearest")
        ax.set(title=f"PC{i}    {100*ev.explained.iloc[i-1]:.1f}%", xticks=[0,3,6,9,12],
               xticklabels=["H1","H4","H7","H10","H13"],yticks=np.arange(7),yticklabels=SHORT)
    fig.colorbar(im,ax=axes,shrink=.8,label="单位特征向量系数")
    save(fig,"pca_loadings")


def mixture_and_scores():
    candidates = read("gmm_candidate_fits")
    grid = candidates[(candidates.r == R_PRIMARY) & candidates.eligible]
    per_k = grid.groupby("k").bic.min()
    delta = per_k-per_k.min()
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.5),layout="constrained")
    ax = axes[0]
    ax.plot(delta.index,delta.values,color=TEAL,lw=1.7)
    ax.scatter(delta.index,delta.values,color=TEAL)
    for k,v in delta.items():
        ax.annotate(f"{v:.1f}",(k,v),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
    ax.set(xlabel="成分数 K", ylabel="相对最低 BIC 的差值",xticks=list(range(1,6)),
           ylim=(-7,delta.max()*1.24), title="同一四维空间的模型选择")
    cv = read("cv_repeats")
    ax = axes[1]
    ax.axhline(0,color=INK,lw=1)
    ax.bar(cv["repeat"],cv.delta_multi_minus_single,color="#579B96",width=.55)
    ax.set(xlabel="五折验证的重复轮次",ylabel="多成分减单高斯（nat/片）",
           title="测试叶片的平均对数似然差",xticks=[1,2,3,4,5],ylim=(-.125,.025))
    for ax in axes:
        ax.grid(axis="y",color="#DBE5E3")
    save(fig,"gmm_validation")

    scores = read("pca_scores").set_index("blade_id")
    audit = read("blade_diagnostics").set_index("blade_id").loc[scores.index]
    fig, ax = plt.subplots(figsize=(6.5,4.2),layout="constrained")
    sc = ax.scatter(scores.PC1,scores.PC2,c=100*audit.max_utilization,cmap=SEQUENTIAL,
                    edgecolor="#446A71",linewidth=.35,s=38)
    ax.axhline(0,color="#A2B1B4",lw=.6,zorder=0)
    ax.axvline(0,color="#A2B1B4",lw=.6,zorder=0)
    pt = scores.loc["Sample5"]
    ax.scatter(pt.PC1,pt.PC2,s=105,facecolors="none",edgecolors=ORANGE,linewidth=1.5)
    ax.annotate("Sample5",(pt.PC1,pt.PC2),xytext=(7,7),textcoords="offset points",color=ORANGE)
    ax.set(xlabel="PC1 得分",ylabel="PC2 得分")
    fig.colorbar(sc,ax=ax,label="每片 91 项中的最大公差占用率（%）")
    save(fig,"blade_scores")


def quality(profile):
    a = profile.pivot(index="feature",columns="section",values="q95_utilization").loc[CODES,SECTIONS].values*100
    fig,ax = plt.subplots(figsize=(9.1,3.55),layout="constrained")
    im = ax.imshow(a,vmin=0,vmax=100,aspect="auto",cmap=SEQUENTIAL)
    ax.set(xticks=range(13),xticklabels=[f"H{s}" for s in SECTIONS],yticks=range(7),yticklabels=SHORT)
    for i in range(7):
        for j in range(13):
            if a[i,j] >= 63:
                ax.text(j,i,f"{a[i,j]:.1f}",ha="center",va="center",color="white",fontsize=9,weight="bold")
    ax.set_xlabel("叶高截面")
    fig.colorbar(im,ax=ax,label="公差占用率第 95 百分位（%）",format=ticker.FormatStrFormatter("%d"))
    save(fig,"tolerance_use")


def calibration_figure():
    null = read("gaussian_null_simulations")
    summary = read("gaussian_null_summary").set_index("test")
    fig, axes = plt.subplots(1,2,figsize=(9.5,3.1),layout="constrained")
    for ax, name, label in zip(axes,["two_means_index","Henze_Zirkler"],
                              ["两组内平方和占比（越小，分离越强）","Henze-Zirkler 统计量（越大，偏离越强）"]):
        obs = summary.loc[name,"observed"]
        ax.hist(null[name],bins=24,color="#9CCDC6",edgecolor="white",lw=.6)
        ax.axvline(obs,lw=2.3,color=ORANGE,label=f"实测 {obs:.3f}")
        ax.set(xlabel=label,ylabel="模拟次数",ylim=(0,ax.get_ylim()[1]*1.18))
        ax.legend(loc="upper right",handlelength=1.2,fontsize=9)
        ax.text(.04,.94,f"校正后 p = {summary.loc[name,'p_holm']:.3f}",transform=ax.transAxes,
                va="top",fontsize=9)
    save(fig,"gaussian_reference")


def hidden_section_figure():
    summary = read("masked_summary").set_index("model")
    pred = read("masked_predictions")
    example = pred[(pred.blade_id=="Sample5") & (pred.field=="CHORD_H1")]
    models = ["training_mean","zscore_single4","tolerance_single4","zscore_singleev90",
              "tolerance_singleev90","ledoit_wolf","adjacent_ols"]
    labels = ["训练均值","标准化 · 4 维","公差缩放 · 4 维","标准化 · 90%","公差缩放 · 90%",
              "收缩协方差","仅用 H2 弦长"]
    y = np.arange(len(labels))
    fig, (left,right) = plt.subplots(1,2,figsize=(10.2,3.75),layout="constrained",sharey=True)
    errors = summary.loc[models,"chord_h1_rmse_mm"].values
    bars = left.barh(y,errors,height=.54,color=["#889BA4",INK,TEAL,INK,TEAL,PAL[1],ORANGE])
    left.bar_label(bars,fmt="%.3f",padding=4,fontsize=9)
    left.set(title="留出叶片的 H1 弦长估计误差",xlabel="均方根误差（mm，越小越好）",
             yticks=y,yticklabels=labels,xlim=(0,errors.max()*1.25))
    left.invert_yaxis()
    right.axvline(example.actual.iloc[0],ls="--",color=ORANGE,lw=1.6)
    for i,model in enumerate(models):
        right.scatter(example[model], i+np.linspace(-.16,.16,len(example)),color=INK,s=20,
                      alpha=.87,edgecolors="white",lw=.35,zorder=3)
    right.set(xlim=(-.37,.07),xticks=[-.3,-.2,-.1,0],
              title="Sample5 的五次留出估计",xlabel="弦长偏差（mm，虚线为实测下限值）")
    right.tick_params(left=False)
    for ax in (left,right):
        ax.grid(axis="x",color="#DBE5E3",lw=.7)
        ax.tick_params(axis="y",length=0,pad=6)
    save(fig,"masked_chord")


def inspection_figure():
    summary = read("inspection_summary")
    s = summary[(summary.scenario=="repeated")&(summary.budget==5)].set_index("policy")
    models = ["equidistant","pca_leverage","section_q95","peak_frequency","optimized_endpoints","optimized"]
    labels = ["等距参照","PCA 系数平方和","截面峰值 P95","峰值出现频次","固定两端再择优","穷举五截面组合"]
    fig, axes = plt.subplots(1,3,figsize=(10.3,3.45),layout="constrained",sharey=True)
    colors = ["#728B98","#728B98","#728B98",PAL[1],TEAL,INK]
    for ax,measure,title,xlabel in zip(axes,["mean_gap","max_gap","peak_hit_rate"],
             ["平均低估","最大低估","捕捉整片峰值"],["百分点，越小越好","百分点，越小越好","百分比，越大越好"]):
        values = 100*s.loc[models,measure].values
        bars = ax.barh(np.arange(len(labels)),values,color=colors,height=.54)
        ax.bar_label(bars,fmt="%.1f" if measure=="peak_hit_rate" else "%.2f",padding=3,fontsize=9)
        ax.set(xlim=(0,values.max()*1.34),xlabel=xlabel,title=title)
        ax.grid(axis="x",color="#DBE5E3",lw=.65)
        ax.tick_params(axis="y",length=0,pad=5)
    axes[0].set(yticks=np.arange(len(labels)),yticklabels=labels)
    axes[0].invert_yaxis()
    save(fig,"inspection_comparison")


def make_figures():
    configure()
    profile = read("section_profiles")
    profiles_and_sd(profile)
    correlation()
    variance_and_loadings()
    mixture_and_scores()
    quality(profile)
    calibration_figure()
    hidden_section_figure()
    inspection_figure()
