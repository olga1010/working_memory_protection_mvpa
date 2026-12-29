#!/usr/bin/env python3
"""
Cross-validated Mahalanobis (crossnobis) distance between the tool and animal patterns of the delay-period betas,
per participant x ROI x condition.

Uses exactly the betas of the decoding analysis: they are read from beta_manifest.csv, written by
scripts/02_decode_category.py (run that first).

For each left-out run: the noise precision is estimated with Ledoit-Wolf shrinkage from the training runs only
(residuals of the training betas around their condition x category means); the tool - animal difference of the
training runs and of the left-out run are combined as d_train' P d_test. Distances are averaged over folds.
The estimator is unbiased, so it scatters around zero (and is often negative) when there is no information.

Output: <outputs>/crossnobis_delay/crossnobis_distance.csv  (subject, roi, condition, crossnobis, n_voxels)
Paths, sample and cores: config.yaml.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nilearn.maskers import NiftiMasker
from sklearn.covariance import LedoitWolf

from .config import path, N_CORES, ROI_NAMES, DECODING_DIR, CROSSNOBIS_DIR

DERIV = path("outputs")
MANIFEST = DERIV / DECODING_DIR / "beta_manifest.csv"
ROIS_DIR = path("rois_dir")
OUT_DIR = DERIV / CROSSNOBIS_DIR
CONDITIONS = ["passive", "easy", "hard"]


def read_manifest():
    if not MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} not found: run scripts/02_decode_category.py first.")
    man = pd.read_csv(MANIFEST)
    missing = [f for f in man.beta_file if not Path(f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} beta files in the manifest do not exist, e.g. {missing[0]}")
    return man


def roi_patterns(subject, roi, betas):
    mask = ROIS_DIR / subject / f"{roi}.nii"
    if not mask.exists():
        print(f"  {subject}: mask missing {mask}")
        return None
    X = NiftiMasker(mask_img=str(mask), standardize=False, detrend=False).fit().transform(betas.beta_file.tolist())
    if X.shape[1] == 0:
        return None
    X = np.nan_to_num(X)                                       # voxels outside the brain mask (NaN) -> 0
    return {"X": X, "condition": betas.condition.values, "category": betas.category.values,
            "run": betas.run.values, "n_voxels": X.shape[1]}


def noise_precision(X, cells):
    """Ledoit-Wolf precision of the residuals around each condition x category mean (training runs only)."""
    R = X.copy()
    for c in np.unique(cells):
        R[cells == c] -= X[cells == c].mean(axis=0)
    return LedoitWolf(assume_centered=True).fit(R).precision_


def category_difference(X, y, cats):
    return X[y == cats[0]].mean(axis=0) - X[y == cats[1]].mean(axis=0)


def crossnobis(d, cats):
    cells = np.char.add(np.char.add(d["condition"].astype(str), "|"), d["category"].astype(str))
    out = {c: [] for c in CONDITIONS}
    for r in np.unique(d["run"]):
        tr = d["run"] != r
        P = noise_precision(d["X"][tr], cells[tr])
        for c in CONDITIONS:
            m = d["condition"] == c
            ytr, yte = d["category"][m & tr], d["category"][m & ~tr]
            if len(np.unique(ytr)) != 2 or len(np.unique(yte)) != 2:
                continue
            out[c].append(float(category_difference(d["X"][m & tr], ytr, cats) @ P
                                @ category_difference(d["X"][m & ~tr], yte, cats)))
    return {c: (float(np.mean(v)) if v else np.nan) for c, v in out.items()}


def process_subject(subject, man_s):
    betas = man_s.sort_values(["condition", "run", "category"]).reset_index(drop=True)
    cats = tuple(sorted(betas.category.unique()))
    rows = []
    for roi in ROI_NAMES:
        d = roi_patterns(subject, roi, betas)
        if d is None:
            continue
        for c, v in crossnobis(d, cats).items():
            rows.append({"subject": subject, "roi": roi, "condition": c, "crossnobis": v, "n_voxels": d["n_voxels"]})
    return rows


def main():
    man = read_manifest()
    subjects = sorted(man.subject.unique())
    print(f"{len(subjects)} participants | {len(man)} delay betas from {MANIFEST} | {N_CORES} cores")
    res = Parallel(n_jobs=N_CORES, verbose=10)(delayed(process_subject)(s, man[man.subject == s]) for s in subjects)
    df = pd.DataFrame([r for sub in res for r in sub])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "crossnobis_distance.csv", index=False)
    print(f"\nnegative distances: {(df.crossnobis < 0).mean():.1%} (expected under the null for an unbiased estimator)")
    print("group mean crossnobis by condition:")
    print(df.groupby("condition").crossnobis.mean().reindex(CONDITIONS).to_string())
    print(f"saved -> {OUT_DIR / 'crossnobis_distance.csv'}")
