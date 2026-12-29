"""
Per-ROI group statistics for decoding accuracy and crossnobis distance -> supplementary tables.

For each measure (decoding: null 0.5; crossnobis: null 0):
  <measure>_roi_vs_null.csv          ROI x condition vs the null, one-tailed, FDR over the 13 MD ROIs
  <measure>_roi_vs_null_pooled.csv   ROI: mean of the three conditions vs the null, one-tailed, FDR
  <measure>_roi_contrasts.csv        ROI x contrast: engagement, demand vs 0, two-tailed, FDR
Columns: mean; diff = mean - null (vs null) or the contrast; ci_lo/ci_hi = 95% CI of diff; dz; t, df, p;
         p_fdr (V1: uncorrected); p_wilcoxon; BF10/BF01 (two-sided JZS); significant (p_fdr < .05).

Output: <outputs>/group_stats/N_all/  (or without_sub-20/ with --exclude sub-20)
"""
from .stats import (parse_args, load, out_dir, vs_null_per_condition, vs_null_pooled, roi_contrasts,
                    save_roi_tables, print_roi_summary)

MEASURES = ["decoding", "crossnobis"]


def run(measure, exclude):
    d = load(measure, exclude)                        # 13 MD ROIs + V1, complete participants only
    per_cond = vs_null_per_condition(d, measure)      # 1. above the null in each condition?
    pooled = vs_null_pooled(d, measure)               # 2. above the null, mean of the three conditions?
    con = roi_contrasts(d)                            # 3. engagement and demand contrasts
    print_roi_summary(measure, d, exclude, per_cond, pooled, con)
    save_roi_tables(measure, per_cond, pooled, con, out_dir(exclude))


def main():
    args = parse_args(__doc__)
    for measure in MEASURES:
        run(measure, args.exclude)
