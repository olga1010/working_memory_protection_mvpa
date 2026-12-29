"""
Shared settings and statistics for the MVPA group analyses.
Used by roi_tests.py, summary.py, the figures and the shuffle control. Paths: config.yaml; statistical options below.
This file is not run itself.

Conventions (as in the manuscript)
  per-ROI tests vs chance/zero : one-tailed (> null), FDR across the 13 MD ROIs, V1 uncorrected
  contrasts                    : two-tailed, FDR across the 13 MD ROIs, V1 uncorrected
      engagement = (easy + hard)/2 - passive        demand = hard - easy
  confidence intervals         : 95%, t distribution (df = n - 1)
  Bayes factors                : JZS, r = 0.707, two-sided (pingouin)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import pingouin as pg

# ============================================================
# SETTINGS
# ============================================================
from .config import path, CFG, DECODING_DIR, SHUFFLED_DIR, CROSSNOBIS_DIR, STATS_DIR
DERIV = path("outputs")
RESULTS = {   # per-participant results of the pattern analyses (delay-period betas)
    "decoding":   DERIV / DECODING_DIR / "decoding_accuracy.csv",
    "crossnobis": DERIV / CROSSNOBIS_DIR / "crossnobis_distance.csv",
}
OUT_ROOT = DERIV / STATS_DIR
TAIL_VS_NULL = "greater"          # per-ROI tests vs chance/zero: "greater" (one-tailed) or "two-sided"
ALPHA = 0.05
N_PERM = 100_000                  # sign-flip permutations (summary tests)
SEED = 2026
# ============================================================

CONDS = ["passive", "easy", "hard"]
CONTRASTS = ["engagement", "demand"]
CTRL = "V1_both_sides"
PRETTY = {"rwEvDsMD_01_IPS_L": "IPS_L", "rwEvDsMD_02_IPS_R": "IPS_R", "rwEvDsMD_03_AIFO_R": "AIFO_R",
          "rwEvDsMD_04_AIFO_L": "AIFO_L", "rwEvDsMD_05_IFJ_R": "IFJ_R", "rwEvDsMD_06_IFJ_L": "IFJ_L",
          "rwEvDsMD_07_ACC": "ACC", "rwEvDsMD_08_PM_R": "PM_R", "rwEvDsMD_09_PM_L": "PM_L",
          "rwEvDsMD_10_aIFS_R": "aIFS_R", "rwEvDsMD_11_pIFS_R": "pIFS_R", "rwEvDsMD_12_aIFS_L": "aIFS_L",
          "rwEvDsMD_13_pIFS_L": "pIFS_L", CTRL: "V1"}
MD = [r for r in PRETTY if r != CTRL]
NULL = {"decoding": 0.5, "crossnobis": 0.0}
VALUE_COL = {"decoding": "accuracy", "crossnobis": "crossnobis"}


# ------------------------------------------------------------ input / output
def parse_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--exclude", nargs="*", default=[], help="participants to drop, e.g. sub-20")
    return ap.parse_args()


def out_dir(exclude=()):
    d = OUT_ROOT / ("N_all" if not exclude else "without_" + "_".join(exclude))
    d.mkdir(parents=True, exist_ok=True)
    return d


def load(measure, exclude=()):
    """Long table subject x roi x condition with column 'val'. Keeps the 13 MD ROIs + V1 only
    (drops e.g. rwBA17_*), and stops if any participant lacks an ROI x condition cell."""
    path = Path(RESULTS[measure])
    if not path.exists():
        found = [str(f) for f in list(DERIV.glob(f"*/{path.name}"))[:10]] if DERIV.is_dir() else []
        raise SystemExit(f"Results file not found: {path}\n"
                         + (f"Files named {path.name} in {DERIV}:\n  " + "\n  ".join(found) if found else
                            f"No {path.name} in any subfolder of DERIV ({DERIV}).")
                         + "\nSet paths: outputs in config.yaml.")
    d = pd.read_csv(path).rename(columns={VALUE_COL[measure]: "val"})
    d = d[d.roi.isin(PRETTY) & ~d.subject.isin(exclude)].copy()
    missing = set(PRETTY) - set(d.roi)
    if missing:
        raise SystemExit(f"{path}: ROIs missing: {sorted(missing)}")
    cells = d.groupby("subject").size()
    if (cells != len(PRETTY) * len(CONDS)).any():
        raise SystemExit(f"{path}: incomplete participants: {cells[cells != len(PRETTY) * len(CONDS)].to_dict()}")
    d["region"] = d.roi.map(PRETTY)
    return d


# ------------------------------------------------------------ statistics
def fdr(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out


def sign_flip_p(x, rng, n_perm=N_PERM):
    """Two-sided sign-flip permutation p for mean(x) = 0."""
    x = np.asarray(x, float)
    null = np.abs((rng.choice([-1.0, 1.0], size=(n_perm, len(x))) * x).mean(1))
    return (np.sum(null >= abs(x.mean())) + 1) / (n_perm + 1)


def test(x, null=0.0, alternative="two-sided", rng=None):
    """One-sample test of x against `null`.
    mean = mean of x (e.g. accuracy); diff = mean - null, the tested quantity; ci_lo/ci_hi = two-sided 95% CI
    of diff (t distribution); dz = diff / sd. p and Wilcoxon use `alternative`; BF is two-sided JZS.
    Sign-flip p (two-sided) only if rng is given."""
    x = np.asarray(x, float); d = x - null; n = len(d)
    t, p = stats.ttest_1samp(d, 0, alternative=alternative)
    se = d.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.975, n - 1) * se
    try:
        pw = stats.wilcoxon(d, alternative=alternative).pvalue
    except ValueError:
        pw = np.nan
    bf10 = float(pg.bayesfactor_ttest(t, n))
    r = dict(n=n, mean=x.mean(), diff=d.mean(), ci_lo=d.mean() - h, ci_hi=d.mean() + h, sd=d.std(ddof=1),
             t=t, df=n - 1, p=p, dz=d.mean() / d.std(ddof=1), p_wilcoxon=pw,
             BF10=bf10, BF01=1 / bf10, alternative=alternative)
    if rng is not None:
        r["p_signflip"] = sign_flip_p(d, rng)
    return r


def contrasts(w):
    """w: subjects x conditions -> per-subject engagement and demand contrasts."""
    return {"engagement": (w["easy"] + w["hard"]) / 2 - w["passive"], "demand": w["hard"] - w["easy"]}


def add_fdr(df, group_col):
    """FDR across the 13 MD ROIs within each level of group_col; V1 uncorrected."""
    df = df.copy(); df["p_fdr"] = np.nan
    for g in df[group_col].unique():
        m = (df[group_col] == g) & (df.roi != CTRL)
        df.loc[m, "p_fdr"] = fdr(df.loc[m, "p"])
        df.loc[(df[group_col] == g) & (df.roi == CTRL), "p_fdr"] = df.loc[(df[group_col] == g) & (df.roi == CTRL), "p"]
    df["significant"] = df.p_fdr < ALPHA
    return df


# ------------------------------------------------------------ per-ROI tables (decoding and crossnobis)
def vs_null_per_condition(d, measure):
    """Each ROI x condition: is there category information? (vs chance/zero, TAIL_VS_NULL, FDR per condition)"""
    rows = [dict(roi=roi, region=PRETTY[roi], condition=c, **test(g.val, NULL[measure], TAIL_VS_NULL))
            for (roi, c), g in d.groupby(["roi", "condition"])]
    return order_rows(add_fdr(pd.DataFrame(rows), "condition"))


def vs_null_pooled(d, measure):
    """Each ROI, mean of the three conditions per participant, vs chance/zero (TAIL_VS_NULL, FDR).
    Not biased towards any condition; also selects the ROIs for the summary in summary.py."""
    pooled = d.groupby(["roi", "subject"]).val.mean().reset_index()
    rows = [dict(roi=roi, region=PRETTY[roi], condition="mean_of_conditions", **test(g.val, NULL[measure], TAIL_VS_NULL))
            for roi, g in pooled.groupby("roi")]
    return order_rows(add_fdr(pd.DataFrame(rows), "condition"))


def roi_contrasts(d):
    """Each ROI: engagement and demand contrasts vs 0 (two-tailed, FDR per contrast)."""
    rows = []
    for roi, g in d.groupby("roi"):
        w = g.pivot(index="subject", columns="condition", values="val")
        for k, v in contrasts(w).items():
            rows.append(dict(roi=roi, region=PRETTY[roi], contrast=k, **test(v)))
    return order_rows(add_fdr(pd.DataFrame(rows), "contrast"))


def order_rows(df):
    """Rows in manuscript order: passive, easy, hard / engagement, demand; ROIs as in PRETTY (V1 last)."""
    key = {**{r: i for i, r in enumerate(PRETTY)}, **{c: i for i, c in enumerate(CONDS + ["mean_of_conditions"])},
           **{c: i for i, c in enumerate(CONTRASTS)}}
    first = "condition" if "condition" in df else "contrast"
    return df.sort_values([first, "roi"], key=lambda col: col.map(key)).reset_index(drop=True)


ROUND = {"mean": 4, "diff": 4, "ci_lo": 4, "ci_hi": 4, "sd": 4, "t": 3, "dz": 3, "p": 5, "p_fdr": 5,
         "p_wilcoxon": 5, "p_signflip": 5, "BF10": 3, "BF01": 3}


def save_roi_tables(measure, per_cond, pooled, con, out):
    per_cond.round(ROUND).to_csv(out / f"{measure}_roi_vs_null.csv", index=False)
    pooled.round(ROUND).to_csv(out / f"{measure}_roi_vs_null_pooled.csv", index=False)
    con.round(ROUND).to_csv(out / f"{measure}_roi_contrasts.csv", index=False)
    print(f"saved -> {out}/{measure}_roi_vs_null.csv, _vs_null_pooled.csv, _contrasts.csv")


def print_roi_summary(measure, d, exclude, per_cond, pooled, con):
    print(f"{measure} | N = {d.subject.nunique()}" + (f" (excluded {', '.join(exclude)})" if exclude else "")
          + f" | vs null: {TAIL_VS_NULL}, FDR over 13 MD ROIs, V1 uncorrected")
    for c in CONDS + ["mean_of_conditions"]:
        s = per_cond[per_cond.condition == c] if c in CONDS else pooled
        md = s[s.roi != CTRL]
        print(f"  vs null, {c:<19}: {md.significant.sum():>2}/13 MD  {list(md[md.significant].region)}"
              f"  | V1 p = {s[s.roi == CTRL].p.iloc[0]:.4f}")
    for k in CONTRASTS:
        md = con[(con.contrast == k) & (con.roi != CTRL)]
        print(f"  {k:<10}: FDR-significant {md.significant.sum()}/13 | BF01 > 3 in {(md.BF01 > 3).sum()}/13"
              f" | uncorrected p < .05: {list(md[md.p < .05].region)}")
