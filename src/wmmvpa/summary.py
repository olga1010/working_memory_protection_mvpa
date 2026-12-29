#!/usr/bin/env python3
"""
Summary across the MD regions that carry category information, and robustness grid, for decoding and crossnobis.

1. ROI SELECTION   MD ROIs whose category information, averaged over the three conditions, is above
                   chance/zero (one-tailed, FDR over 13 MD ROIs). Selection uses the SUM of conditions; the
                   contrasts use DIFFERENCES (weights summing to zero), so selection does not bias them.
2. SUMMARY         per-subject mean over the selected ROIs -> engagement and demand
                   (t-test, Wilcoxon, sign-flip permutation, JZS Bayes factor), leave-one-ROI-out.
                   Category information is tested over ALL 13 MD ROIs only (testing it in the selected ROIs
                   would be circular); the all-MD contrasts are reported alongside for completeness.
3. MIXED MODEL     val ~ engagement + demand + ROI + (1 + engagement + demand | subject), selected ROIs
                   (REML), and likelihood-ratio test of contrast x ROI (ML).
4. AGREEMENT       per-subject summary contrasts, decoding vs crossnobis.
5. ROBUSTNESS      2 measures x 2 samples (N = 22 / without sub-20); ROI selection redone in every cell.
                   Table + forest plot.

Scaling: decoding = raw accuracy; crossnobis = each ROI divided by its SD over subjects x conditions
(raw distances are ~10x larger in IPS, so an unscaled mean would mostly be IPS).

Usage
  python scripts/05_selected_regions_summary.py               # N = 22, + robustness grid
  python scripts/05_selected_regions_summary.py --exclude sub-20
Paths: config.yaml; statistical options: stats.py
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .stats import (OUT_ROOT, SEED, TAIL_VS_NULL, ALPHA, CONDS, CONTRASTS, MD, PRETTY, NULL, ROUND,
                          parse_args, out_dir, load, fdr, test, contrasts)

from .stats import CFG
_EXCL = CFG["robustness_exclude"]
ROBUSTNESS_SAMPLES = {"N = 22": [], f"N = {22 - len(_EXCL)} (no {', '.join(_EXCL)})": _EXCL}
MEASURES = ["decoding", "crossnobis"]
CODE = {"passive": (-2 / 3, 0.0), "easy": (1 / 3, -0.5), "hard": (1 / 3, 0.5)}   # mixed-model contrast coding


# ------------------------------------------------------------ building blocks
def prepare(d, measure):
    """MD ROIs only; crossnobis ROI-scaled, decoding raw."""
    md = d[d.roi.isin(MD)].copy()
    if measure == "crossnobis":
        md["val"] = md.val / md.groupby("roi").val.transform(lambda v: v.std(ddof=1))
    return md


def select_rois(d, measure):
    """MD ROIs with category information (mean of conditions) above null, one-tailed, FDR."""
    pooled = d[d.roi.isin(MD)].groupby(["roi", "subject"]).val.mean()
    rows = [dict(roi=r, region=PRETTY[r], **test(g.values, NULL[measure], TAIL_VS_NULL)) for r, g in pooled.groupby(level=0)]
    S = pd.DataFrame(rows); S["p_fdr"] = fdr(S.p); S["selected"] = S.p_fdr < ALPHA
    return S


def summary_rows(md, rois, measure, label, rng, presence=False):
    """Per-subject mean over `rois` -> contrasts (and, if presence, category information vs null).
    md is already scaled (crossnobis / ROI SD), so the null is 0.5 for decoding and 0 for crossnobis."""
    w = md[md.roi.isin(rois)].groupby(["subject", "condition"]).val.mean().unstack()[CONDS]
    rows = []
    if presence:
        rows.append(dict(measure=measure, rois=label, n_rois=len(rois), effect="category_information",
                         **test(w.mean(axis=1), NULL[measure], "two-sided", rng)))
    for k, v in contrasts(w).items():
        rows.append(dict(measure=measure, rois=label, n_rois=len(rois), effect=k, **test(v, 0.0, "two-sided", rng)))
    return rows, pd.DataFrame(contrasts(w))


def fit_lmm(df, formula, reml):
    """Random intercept + engagement/demand slopes; simpler structures if the full one fails."""
    m, re = None, None
    for re in ["~engagement+demand", "~demand", "1"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m = smf.mixedlm(formula, df, groups="subject", re_formula=re).fit(reml=reml, method=["lbfgs"])
            except (np.linalg.LinAlgError, ValueError):
                continue
        if m.converged:
            return m, re
    return m, re


def mixed_model(md, rois, measure, label):
    x = md[md.roi.isin(rois)].copy()
    x["engagement"] = x.condition.map(lambda c: CODE[c][0]); x["demand"] = x.condition.map(lambda c: CODE[c][1])
    rows = []
    m, re = fit_lmm(x, "val ~ engagement + demand + C(region)", reml=True)
    if m is None:
        print(f"  {measure} {label}: mixed model could not be fitted"); return []
    for term in CONTRASTS:
        ci = m.conf_int().loc[term]
        rows.append(dict(measure=measure, rois=label, test="fixed_effect", term=term, estimate=m.params[term],
                         ci_lo=ci[0], ci_hi=ci[1], z=m.tvalues[term], p=m.pvalues[term],
                         random_effects=re, converged=m.converged))
    if len(rois) > 1:
        m0, re0 = fit_lmm(x, "val ~ engagement + demand + C(region)", reml=False)
        m1, re1 = fit_lmm(x, "val ~ (engagement + demand) * C(region)", reml=False)
        if m0 is not None and m1 is not None and re0 == re1:
            chi2 = 2 * (m1.llf - m0.llf); df = len(m1.fe_params) - len(m0.fe_params)
            rows.append(dict(measure=measure, rois=label, test="LRT_contrast_x_ROI", term=f"chi2({df})",
                             estimate=chi2, p=stats.chi2.sf(chi2, df), random_effects=re0,
                             converged=m0.converged and m1.converged))
    return rows


# ------------------------------------------------------------ one sample
def analyse(exclude):
    rng = np.random.default_rng(SEED)
    sel_tabs, summ, loo, lmm, subj = [], [], [], [], {}
    for measure in MEASURES:
        d = load(measure, exclude); md = prepare(d, measure)
        S = select_rois(d, measure); S.insert(0, "measure", measure); sel_tabs.append(S)
        chosen = list(S[S.selected].roi)
        if not chosen:
            print(f"  {measure}: no MD ROI above null - summary over selected ROIs skipped")
        else:
            rows, subj[measure] = summary_rows(md, chosen, measure, "selected", rng); summ += rows
            if len(chosen) > 2:
                for r in chosen:
                    rows, _ = summary_rows(md, [x for x in chosen if x != r], measure, f"selected_drop_{PRETTY[r]}", rng)
                    loo += [x for x in rows if x["effect"] in CONTRASTS]
            lmm += mixed_model(md, chosen, measure, "selected")
        rows, _ = summary_rows(md, MD, measure, "all_MD", rng, presence=True); summ += rows
        lmm += mixed_model(md, MD, measure, "all_MD")
    return pd.concat(sel_tabs), pd.DataFrame(summ), pd.DataFrame(loo), pd.DataFrame(lmm), subj


def report(exclude, sel, summ, loo, lmm, subj, out):
    rnd = {**ROUND, "estimate": 4, "z": 3}
    sel.round(rnd).to_csv(out / "summary_roi_selection.csv", index=False)
    summ.round(rnd).to_csv(out / "summary_contrasts.csv", index=False)
    loo.round(rnd).to_csv(out / "summary_leave_one_roi_out.csv", index=False)
    lmm.round(rnd).to_csv(out / "summary_mixed_model.csv", index=False)
    print(f"\nN = {summ.n.iloc[0]}" + (f" (excluded {', '.join(exclude)})" if exclude else ""))
    for measure in MEASURES:
        s = sel[(sel.measure == measure) & sel.selected]
        print(f"\n== {measure}: selected ROIs ({len(s)}/13): {', '.join(s.region)}")
        for label in ["selected", "all_MD"]:
            for _, r in summ[(summ.measure == measure) & (summ.rois == label)].iterrows():
                bf = f"BF10 = {r.BF10:.2f}" if r.BF10 >= 1 else f"BF01 = {r.BF01:.2f}"
                print(f"  {label:<8} {r.effect:<20} diff {r['diff']:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
                      f"  t({r.df}) = {r.t:5.2f}, p = {r.p:.4f}, dz = {r.dz:+.2f}, "
                      f"{bf}, sign-flip p = {r.p_signflip:.4f}")
        L = loo[loo.measure == measure]
        for k in CONTRASTS:
            g = L[L.effect == k]
            if len(g): print(f"  leave-one-ROI-out {k}: p = {g.p.min():.3f}-{g.p.max():.3f}")
        for _, r in lmm[(lmm.measure == measure) & (lmm.rois == "selected")].iterrows():
            if r.test == "fixed_effect":
                print(f"  mixed model {r.term}: b = {r.estimate:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}], p = {r.p:.4f}"
                      f" (random: {r.random_effects}, converged: {r.converged})")
            else:
                print(f"  contrast x ROI: {r.term} = {r.estimate:.2f}, p = {r.p:.4f}")
    if len(subj) == 2:
        j = subj["decoding"].join(subj["crossnobis"], lsuffix="_dec", rsuffix="_cn", how="inner")
        ag = pd.DataFrame([dict(contrast=k, n=len(j), pearson_r=stats.pearsonr(j[k + "_dec"], j[k + "_cn"])[0],
                                spearman_rho=stats.spearmanr(j[k + "_dec"], j[k + "_cn"])[0]) for k in CONTRASTS])
        ag.round(3).to_csv(out / "summary_measure_agreement.csv", index=False)
        print("\n== decoding vs crossnobis, per-subject contrasts (selected ROIs): "
              + ", ".join(f"{r.contrast} r = {r.pearson_r:.2f}" for r in ag.itertuples()))
    print(f"\nsaved -> {out}/summary_*.csv")


# ------------------------------------------------------------ robustness grid
MEAS_COL = {"decoding": "#1f4e79", "crossnobis": "#c0504d"}
MEAS_MARK = {"decoding": "o", "crossnobis": "s"}
PANELS = [("all_MD", "category_information", "Category information\n(all 13 MD ROIs, mean of conditions)"),
          ("selected", "engagement", "Engagement\n(easy + hard)/2 − passive"),
          ("selected", "demand", "Demand\nhard − easy")]


def robustness_grid():
    rows = []
    for sname, excl in ROBUSTNESS_SAMPLES.items():
        sel, summ, *_ = analyse(excl)
        for _, r in summ.iterrows():
            s = sel[(sel.measure == r.measure) & sel.selected]
            rows.append(dict(measure=r.measure, sample=sname, rois=r.rois, n_rois=r.n_rois,
                             selected=", ".join(s.region) if r.rois == "selected" else "all 13",
                             effect=r.effect, n=r.n, estimate=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                             t=r.t, p=r.p, dz=r.dz, dz_lo=r.ci_lo / r.sd, dz_hi=r.ci_hi / r.sd,
                             BF10=r.BF10, BF01=r.BF01))
    return pd.DataFrame(rows)


def plot_grid(G, path):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 240, "savefig.bbox": "tight"})
    order = [(m, s) for m in MEAS_MARK for s in ROBUSTNESS_SAMPLES]
    labels = [f"{m}, {s.split(' (')[0]}" for m, s in order]
    y = np.arange(len(order))[::-1].astype(float); y[len(order) // 2:] -= 0.4
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9), sharey=True)
    for ax, (rois, eff, title) in zip(axes, PANELS):
        S = G[(G.rois == rois) & (G.effect == eff)].set_index(["measure", "sample"]).reindex(order).reset_index()
        ax.axvline(0, color="#333", lw=1.2, zorder=0)
        for yi, r in zip(y, S.itertuples()):
            if pd.isna(r.dz): continue
            full = r.sample == "N = 22"
            ax.errorbar(r.dz, yi, xerr=[[r.dz - r.dz_lo], [r.dz_hi - r.dz]], fmt="none",
                        ecolor=MEAS_COL[r.measure], elinewidth=1.3, capsize=2, zorder=2)
            ax.scatter(r.dz, yi, marker=MEAS_MARK[r.measure], s=42, zorder=3, lw=1.3,
                       color=MEAS_COL[r.measure] if full else "white", edgecolor=MEAS_COL[r.measure])
            lab = f"BF₁₀ = {r.BF10:.1f}" if r.BF10 >= 1 else f"BF₀₁ = {r.BF01:.1f}"
            ax.text(1.02, yi, lab + ("*" if r.p < .05 else ""), transform=ax.get_yaxis_transform(),
                    fontsize=7.5, va="center", color="#333")
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("Effect size dz (95% CI)", fontsize=9.5)
        ax.grid(axis="x", color="#eee"); ax.set_axisbelow(True)
        ax.set_xlim(min(-0.4, S.dz_lo.min() - .1), max(0.4, S.dz_hi.max() + .1))
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=8.5)
    h = [Line2D([], [], color=MEAS_COL[m], lw=0, marker=mk, ms=7, label=m) for m, mk in MEAS_MARK.items()]
    h += [Line2D([], [], color="#555", lw=0, marker="o", ms=7, mfc="white", label=list(ROBUSTNESS_SAMPLES)[1])]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.24))
    fig.text(0.99, -0.24, "* p < .05 (two-tailed)   contrasts: ROIs selected per analysis",
             ha="right", fontsize=8, color="#333")
    plt.subplots_adjust(wspace=0.55)
    fig.savefig(path.with_suffix(".png")); fig.savefig(path.with_suffix(".pdf"))


def main():
    a = parse_args(__doc__)
    report(a.exclude, *analyse(a.exclude), out_dir(a.exclude))
    print("\nRobustness grid (2 measures x 2 samples) ...")
    G = robustness_grid()
    rd = OUT_ROOT / "robustness"; rd.mkdir(parents=True, exist_ok=True)
    G.round(4).to_csv(rd / "robustness_grid.csv", index=False)
    plot_grid(G, rd / "robustness_grid")
    for rois, eff, _ in PANELS:
        s = G[(G.rois == rois) & (G.effect == eff)]
        print(f"  {eff:<20} ({rois}): dz {s.dz.min():+.2f} to {s.dz.max():+.2f}, p < .05 in {(s.p < .05).sum()}/{len(s)}, "
              f"BF01 > 3 in {(s.BF01 > 3).sum()}/{len(s)}")
    print(f"saved -> {rd}/robustness_grid.csv/.png/.pdf")
