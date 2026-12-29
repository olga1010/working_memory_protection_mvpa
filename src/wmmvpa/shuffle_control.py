#!/usr/bin/env python3
"""
Label-shuffle control (Supplementary Materials, Validity checks).

Run scripts/02_decode_category.py once more with --shuffle (category labels shuffled within each run).
With shuffled labels the pipeline should give chance accuracy everywhere; this script tests that and puts the
shuffled and true-label accuracies side by side.

Inputs (in paths.outputs, config.yaml):
  decoding_delay_shuffled/decoding_accuracy.csv   (shuffled labels)
  decoding_delay/decoding_accuracy.csv            (true labels)
Output: group_stats/N_all/shuffle_control.csv, and a printed summary for the text.

Usage: python scripts/07_label_shuffle_control.py [--exclude sub-20]
"""
import numpy as np
import pandas as pd
from scipy import stats
import pingouin as pg
from .stats import DERIV, RESULTS, PRETTY, MD, SHUFFLED_DIR, out_dir, parse_args

SHUFFLED_CSV = DERIV / SHUFFLED_DIR / "decoding_accuracy.csv"
REAL_CSV = RESULTS["decoding"]


def read(path, exclude):
    if not path.exists():
        raise SystemExit(f"Not found: {path}\nRun scripts/02_decode_category.py --shuffle first."
                         if path == SHUFFLED_CSV else f"Not found: {path}")
    d = pd.read_csv(path)
    return d[d.roi.isin(PRETTY) & ~d.subject.isin(exclude)]


def main():
    a = parse_args(__doc__)
    sh, real = read(SHUFFLED_CSV, a.exclude), read(REAL_CSV, a.exclude)

    # per subject x ROI, mean over the three conditions
    s_roi = sh.groupby(["subject", "roi"]).accuracy.mean().unstack()
    r_roi = real.groupby(["subject", "roi"]).accuracy.mean().unstack()

    rows = []
    for roi in PRETTY:
        x = s_roi[roi].values
        t, p = stats.ttest_1samp(x, 0.5)
        rows.append(dict(roi=PRETTY[roi], shuffled=100 * x.mean(), true=100 * r_roi[roi].mean(),
                         t=t, p_two_sided=p))
    tab = pd.DataFrame(rows)

    md = s_roi[[r for r in MD if r in s_roi]].mean(axis=1).values
    t, p = stats.ttest_1samp(md, 0.5)
    bf01 = 1 / float(pg.bayesfactor_ttest(t, len(md)))
    n_sig = int((tab.p_two_sided < .05).sum())

    out = out_dir(a.exclude) / "shuffle_control.csv"
    tab.round(4).to_csv(out, index=False)
    print(tab.round(3).to_string(index=False))
    print(f"\nGrand mean with shuffled labels: {100 * sh.accuracy.mean():.1f}%")
    print(f"MD mean vs 50%: t({len(md) - 1}) = {t:.2f}, p = {p:.2f}, BF01 = {bf01:.1f}")
    print(f"ROIs differing from chance (uncorrected, two-sided): {n_sig} of {len(tab)}")
    v1 = tab[tab.roi == "V1"].iloc[0] if (tab.roi == "V1").any() else None
    if v1 is not None:
        print(f"V1: {v1.shuffled:.1f}% shuffled vs {v1.true:.1f}% true labels")
    print(f"saved -> {out}")
