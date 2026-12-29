#!/usr/bin/env python3
"""
Per measure (crossnobis, decoding), three forest panels side by side:
  LEFT   — category information per ROI and condition (passive/easy/hard),
           mean ± 95% CI against the null (0 for crossnobis, 50% for decoding).
  MIDDLE — task engagement contrast: (easy + hard)/2 − passive, mean ± 95% CI.
  RIGHT  — interrupter demand contrast: hard − easy, mean ± 95% CI.
Filled circles = 95% CI excludes zero (uncorrected); V1 (grey square) is the sensory comparison region.
Decoding is plotted in percent (contrasts in percentage points).
Inputs: the result files set in stats.py (RESULTS), so figures and statistics always use the same data.
Usage: python scripts/06_figures.py [--exclude sub-20]

No heatmap (a null has no pattern to show; forests carry effect size + CI).
"""
import pandas as pd, numpy as np
from scipy import stats
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator, MultipleLocator
from .stats import load, out_dir, parse_args, CONTRASTS as _C   # same inputs as the statistics

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
    "axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":240,"savefig.bbox":"tight"})

CONDS=["passive","easy","hard"]
COND_COL={"passive":"#56B4E9","easy":"#E69F00","hard":"#009E73"}   # Okabe-Ito (colour-blind safe); match behaviour plot
CTRL="V1_both_sides"
PRETTY={"rwEvDsMD_01_IPS_L":"IPS · L","rwEvDsMD_02_IPS_R":"IPS · R","rwEvDsMD_03_AIFO_R":"AIFO · R",
"rwEvDsMD_04_AIFO_L":"AIFO · L","rwEvDsMD_05_IFJ_R":"IFJ · R","rwEvDsMD_06_IFJ_L":"IFJ · L",
"rwEvDsMD_07_ACC":"ACC","rwEvDsMD_08_PM_R":"PM · R","rwEvDsMD_09_PM_L":"PM · L",
"rwEvDsMD_10_aIFS_R":"aIFS · R","rwEvDsMD_11_pIFS_R":"pIFS · R","rwEvDsMD_12_aIFS_L":"aIFS · L",
"rwEvDsMD_13_pIFS_L":"pIFS · L","V1_both_sides":"V1"}

def fdr(p):
    p=np.asarray(p,float);n=len(p);o=np.argsort(p)
    q=p[o]*n/(np.arange(n)+1);q=np.minimum.accumulate(q[::-1])[::-1]
    out=np.empty(n);out[o]=np.clip(q,0,1);return out

def roi_order(d):
    m=d.groupby("roi").val.mean().sort_values(ascending=False)
    return [r for r in m.index if r!=CTRL]+[CTRL]   # MD by magnitude, V1 last (bottom)

def ci95(x):
    x=np.asarray(x); se=x.std(ddof=1)/np.sqrt(len(x))
    return x.mean(),stats.t.ppf(0.975,len(x)-1)*se   # t-based 95% CI (df = n-1), matches the t-tests

def panel_percond(ax, d, ref, order, xlabel, show_ylabels=True):
    yrow=len(order)-1-np.arange(len(order))
    off={"passive":+0.22,"easy":0.0,"hard":-0.22}
    ax.axvline(ref,color="#333",lw=1.2,zorder=0)
    for roi,yb in zip(order,yrow):
        for c in CONDS:
            x=d[(d.roi==roi)&(d.condition==c)].val.values
            m,ci=ci95(x)
            ax.errorbar(m,yb+off[c],xerr=ci,fmt="o",ms=4.5,color=COND_COL[c],
                        ecolor=COND_COL[c],elinewidth=1.3,capsize=2,zorder=3)
    ax.set_yticks(yrow)
    if show_ylabels:
        ax.set_yticklabels([PRETTY[r] for r in order],fontsize=9)
        for t,r in zip(ax.get_yticklabels(),order):
            if r==CTRL: t.set_style("italic"); t.set_color("#555")
    else:
        ax.set_yticklabels([])
    ax.axhline(0.5,color="#333",lw=1,ls="--",zorder=1)   # dashed separator above V1
    ax.set_xlabel(xlabel,fontsize=9.5)
    if ref==50: ax.xaxis.set_major_locator(MultipleLocator(5))   # decoding: 45, 50, 55, 60 (chance labelled)
    else:       ax.xaxis.set_major_locator(MaxNLocator(nbins=5))  # crossnobis: at most ~5 ticks
    #ax.set_title("Category information",fontsize=11,fontweight="bold",loc="left")
    ax.grid(axis="x",color="#eee"); ax.set_axisbelow(True)
    for c in CONDS:
        ax.errorbar([],[],xerr=[],fmt="o",ms=4.5,color=COND_COL[c],label=c.capitalize())
    leg=ax.legend(fontsize=7.5,frameon=True,loc="lower right",bbox_to_anchor=(1.0,0.10),
                  title="interrupter",title_fontsize=7.5,fancybox=False,framealpha=1.0,
                  borderpad=0.6,handletextpad=0.4)
    leg.get_frame().set_edgecolor("#333"); leg.get_frame().set_linewidth(0.8)

def panel_contrast(ax, d, order, kind, title, xlabel, show_ylabels=True):
    """kind: 'engagement' = (easy+hard)/2 - passive ; 'demand' = hard - easy"""
    rows=[]
    for roi in order:
        w=d[d.roi==roi].pivot(index="subject",columns="condition",values="val").dropna(subset=CONDS)
        if kind=="engagement":
            a=(w["easy"]+w["hard"])/2; b=w["passive"]
        else:
            a=w["hard"]; b=w["easy"]
        diff=a-b; m,ci=ci95(diff); t,p=stats.ttest_rel(a,b)
        rows.append(dict(roi=roi,diff=m,ci=ci,lo=m-ci,hi=m+ci,p=p))
    S=pd.DataFrame(rows).set_index("roi").loc[order].reset_index()
    md=S.roi!=CTRL; S["pfdr"]=np.nan
    S.loc[md,"pfdr"]=fdr(S.loc[md,"p"].values); S.loc[~md,"pfdr"]=S.loc[~md,"p"]
    y=len(S)-1-np.arange(len(S))
    ax.axvline(0,color="#333",lw=1.2)
    ax.errorbar(S["diff"],y,xerr=S["ci"],fmt="none",ecolor="#999",elinewidth=1.5,capsize=2.5)
    for yi,(_,r) in zip(y,S.iterrows()):
        if r.roi==CTRL:
            ax.scatter(r["diff"],yi,s=70,marker="s",color="#7f8c8d",edgecolor="k",lw=1,zorder=3)
        else:
            excl=(r.hi<0)or(r.lo>0)
            ax.scatter(r["diff"],yi,s=52,color="#333333" if excl else "white",
                       edgecolor="#333333" if excl else "#888",lw=1.3,zorder=3)
    ax.set_yticks(y)
    if show_ylabels:
        ax.set_yticklabels([PRETTY[r] for r in S.roi],fontsize=8.5)
        for t,r in zip(ax.get_yticklabels(),S.roi):
            if r==CTRL: t.set_style("italic"); t.set_color("#555")
    else:
        ax.set_yticklabels([])
    ax.axhline(0.5,color="#333",lw=1,ls="--",zorder=1)   # dashed separator above V1
    lim=1.1*np.nanmax(np.abs(np.r_[S.lo.values,S.hi.values]))
    ax.set_xlim(-lim,lim)                                # zero centred
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4,symmetric=True))
    ax.set_xlabel(xlabel,fontsize=9)
    ax.set_title(title,fontsize=11,fontweight="bold",loc="left")
    ax.grid(axis="x",color="#eee"); ax.set_axisbelow(True)

def make(measure, ref, xnull, suptitle, out, exclude=()):
    d=load(measure, exclude)          # 13 MD ROIs + V1, column 'val' (checked complete)
    valcol="accuracy" if measure=="decoding" else "crossnobis"
    if valcol=="accuracy":            # proportion -> percent: 0.53 -> 53, contrasts in percentage points
        d["val"]=d["val"]*100
        ref=50
    order=roi_order(d)
    fig=plt.figure(figsize=(13,5.8))
    gs=GridSpec(1,3,wspace=0.10,width_ratios=[1.35,1,1])
    unit = "crossnobis" if valcol=="crossnobis" else "accuracy (pp)"
    panel_percond(fig.add_subplot(gs[0]),d,ref,order,xnull,show_ylabels=True)
    panel_contrast(fig.add_subplot(gs[1]),d,order,"engagement",
                   "",f"Δ {unit}\nengagement ((easy + hard)/2 − passive)",show_ylabels=False)
    panel_contrast(fig.add_subplot(gs[2]),d,order,"demand",
                   "",f"Δ {unit}\ndemand (hard − easy)",show_ylabels=False)
    fig.suptitle(suptitle,fontsize=13,fontweight="bold",y=1.02)
    fig.savefig(out); print(f"saved {out}")

def main():
    a = parse_args(__doc__)
    out = out_dir(a.exclude)
    make("crossnobis", 0.0, "crossnobis distance (vs 0)", "", out / "fig4_crossnobis_forests.png", a.exclude)
    make("decoding", 0.5, "decoding accuracy (%; chance = 50)", "", out / "fig3_decoding_forests.png", a.exclude)