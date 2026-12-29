#!/usr/bin/env python3
"""
Figure 5 - Summary across MD regions (style matched to the forest plots).

Per-participant engagement ((easy + hard)/2 - passive) and demand (hard - easy) contrasts, averaged over the
MD regions that carry category information, for decoding accuracy (left, percentage points) and crossnobis
distance (right, ROI-scaled units: each ROI divided by its SD over participants x conditions).

The regions and the values are computed with the same functions as summary.py (ROI selection: mean of
the three conditions above chance/zero, one-tailed, FDR over the 13 MD ROIs), so the figure always matches
the statistics. Inputs: RESULTS in stats.py.

Marker convention as in the forest plots: group mean filled dark if its 95% CI excludes 0, open otherwise;
grey CI bars; solid line at zero. Colours: Okabe-Ito colour-blind-safe palette.

Usage: python scripts/06_figures.py [--exclude sub-20]
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from .stats import load, out_dir, parse_args, PRETTY
from .summary import prepare, select_rois, summary_rows

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

CONTRASTS = [("engagement", "(easy + hard)/2\n− passive"), ("demand", "hard − easy")]
CON_COL = {"engagement": "#0072B2", "demand": "#D55E00"}   # Okabe-Ito blue / vermillion
SEED = 1                                                   # horizontal jitter only
SHOW_STATS = False                                         # True = print t and p above each contrast


def selected_contrasts(measure, exclude):
    """Per-subject contrasts over the selected ROIs, exactly as in summary.py."""
    d = load(measure, exclude)
    sel = select_rois(d, measure)
    rois = list(sel[sel.selected].roi)
    _, c = summary_rows(prepare(d, measure), rois, measure, "selected", rng=None)
    return c, [PRETTY[r].replace("_", "-") for r in rois]


def ci95(x):
    x = np.asarray(x); se = x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * se          # t-based, matches the t-tests


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def panel(ax, c, title, ylabel, rng):
    ax.axhline(0, color="#333", lw=1.2, zorder=1)
    for i, (key, lab) in enumerate(CONTRASTS):
        d = c[key].values; m, ci = ci95(d); t, p = stats.ttest_1samp(d, 0)
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(d)), d, s=24, color=CON_COL[key],
                   alpha=0.6, edgecolor="none", zorder=2)
        ax.errorbar(i + 0.32, m, yerr=ci, fmt="none", ecolor="#999", elinewidth=1.5, capsize=2.5, zorder=3)
        excl = (m + ci < 0) or (m - ci > 0)
        ax.scatter(i + 0.32, m, s=60, color="#333333" if excl else "white",
                   edgecolor="#333333" if excl else "#888", lw=1.3, zorder=4)
        if SHOW_STATS:
            ax.text(i + 0.1, 1.0, f"t({len(d) - 1}) = {t:.2f}".replace("-", "−") + f"\n{fmt_p(p)}",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks([i + 0.1 for i in range(len(CONTRASTS))])
    ax.set_xticklabels([f"{k.capitalize()}\n{lab}" for k, lab in CONTRASTS], fontsize=9)
    ax.set_xlim(-0.45, len(CONTRASTS) - 0.25)
    lim = np.abs(ax.get_ylim()).max(); ax.set_ylim(-lim, lim)        # symmetric around zero
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=9, color="#555", loc="left", pad=30 if SHOW_STATS else 8)
    ax.grid(axis="y", color="#eee"); ax.set_axisbelow(True)


def main():
    a = parse_args(__doc__)
    rng = np.random.default_rng(SEED)
    dec, dec_rois = selected_contrasts("decoding", a.exclude)
    dec = dec * 100                                                    # percentage points
    cn, cn_rois = selected_contrasts("crossnobis", a.exclude)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6), gridspec_kw={"wspace": 0.35})
    panel(axes[0], dec, "A  Decoding: " + ", ".join(dec_rois), "Δ decoding accuracy (percentage points)", rng)
    panel(axes[1], cn, "B  Crossnobis: " + ", ".join(cn_rois), "Δ crossnobis distance (ROI-scaled units)", rng)
    out = out_dir(a.exclude) / "fig5_selected_regions_summary.png"
    fig.savefig(out)
    print(f"saved {out}  (n = {len(dec)}; decoding ROIs: {', '.join(dec_rois)}; crossnobis ROIs: {', '.join(cn_rois)})")
