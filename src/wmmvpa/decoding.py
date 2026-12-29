#!/usr/bin/env python3
"""
Category decoding (tool vs animal) from delay-period betas of the three-epoch first-level GLMs.

Betas are labelled from each run's own SPM.mat (SPM.xX.name + SPM.Vbeta), never from file names or positions:
    regressor "Sn(1) delay_hard_tool*bf(1)"  ->  condition = hard, category = tool, file = beta_0005.nii
Only the six delay_* regressors are used.

Step 1  manifest of every beta used        -> <outputs>/decoding_delay/beta_manifest.csv  (check it!)
Step 2  decoding per participant x ROI x condition:
        LinearSVC (C = 1), z-scored within the training set, leave-one-run-out cross-validation.

Output: <outputs>/decoding_delay/decoding_accuracy.csv  (subject, roi, condition, accuracy, p_value, n_voxels)
        With --shuffle (label-shuffle control) everything goes to decoding_delay_shuffled/.

Usage
  python scripts/02_decode_category.py              # main analysis
  python scripts/02_decode_category.py --shuffle    # label-shuffle control: categories shuffled within each run
Paths and the sample: config.yaml.
"""
import argparse
import glob
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nilearn.maskers import NiftiMasker
from scipy.io import loadmat
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import path, SUBJECTS, FUNC, MODEL_PREFIX, N_CORES, ROI_NAMES, DECODING_DIR, SHUFFLED_DIR

warnings.filterwarnings("ignore", message=".*standardize.*", category=FutureWarning)   # nilearn deprecation notice

# =============================================================================
# OPTIONS
# =============================================================================
SHUFFLE_LABELS = "--shuffle" in sys.argv   # label-shuffle control (set with --shuffle): accuracy must be ~50%
N_PERMUTATIONS = 0        # single-subject permutation p-values; 0 = skip (the group statistics do not use them)
RANDOM_SEED = 42
# =============================================================================

SPM_GLOB = str(path("data_root") / "{subject}" / FUNC / (MODEL_PREFIX + "*") / "SPM.mat")
ROIS_DIR = path("rois_dir")
OUT_DIR = path("outputs", must_exist=False) / (SHUFFLED_DIR if SHUFFLE_LABELS else DECODING_DIR)
CONDITIONS = ["passive", "easy", "hard"]
CATEGORIES = ["tool", "animal"]
EXPECTED_COLUMNS = 21     # 6 delay + 2 encoding + 6 probe + 6 motion + constant
DELAY_RE = re.compile(r"^Sn\(1\)\s+delay_(passive|easy|hard)_(tool|animal)\*bf\(1\)$")


# ----------------------------------------------------------------------------- step 1: manifest
def betas_from_spm(spm_path, subject):
    """The delay betas of one run, labelled from its SPM.mat."""
    spm = loadmat(spm_path, struct_as_record=False, squeeze_me=True)["SPM"]
    names = [str(n) for n in np.atleast_1d(spm.xX.name)]
    vbeta = np.atleast_1d(spm.Vbeta)
    run = int(re.search(r"(\d+)$", Path(spm_path).parent.name).group(1))
    scan = str(np.atleast_1d(spm.xY.P)[0]).strip().split(",")[0]      # image the GLM was fitted to (first volume)
    rows = []
    for i, nm in enumerate(names):
        m = DELAY_RE.match(nm)
        if not m:
            continue
        rows.append(dict(subject=subject, run=run, condition=m.group(1), category=m.group(2), regressor=nm,
                         beta_index=i + 1, beta_file=str(Path(spm_path).parent / str(vbeta[i].fname)),
                         n_columns=len(names), n_scans=int(spm.nscan),
                         fitted_image=re.split(r"[\\/]", scan)[-1]))   # works for Windows paths too
    return rows


def build_manifest():
    rows = []
    for s in SUBJECTS:
        paths = sorted(glob.glob(SPM_GLOB.format(subject=s)))
        if not paths:
            print(f"WARNING {s}: no SPM.mat found")
            continue
        for p in paths:
            rows += betas_from_spm(p, s)
    man = pd.DataFrame(rows)
    if man.empty:
        raise SystemExit(f"No delay betas found.\n  Looked for: {SPM_GLOB}\n"
                         "  -> check data_root, func_folder and model_folder_prefix in config.yaml.")

    problems = []
    for (s, r), g in man.groupby(["subject", "run"]):
        cells = set(zip(g.condition, g.category))
        if cells != {(k, c) for k in CONDITIONS for c in CATEGORIES} or len(g) != len(cells):
            problems.append(f"{s} run {r}: delay betas {sorted(cells)}")
        if (g.n_columns != EXPECTED_COLUMNS).any():
            problems.append(f"{s} run {r}: {g.n_columns.iloc[0]} columns (expected {EXPECTED_COLUMNS})")
    problems += [f"missing file: {f}" for f in [f for f in man.beta_file if not Path(f).exists()][:10]]
    if not (man.beta_index <= 6).all():
        problems.append("some delay betas are not betas 1-6 - check the regressor order")
    img_run = man.fitted_image.str.extract(r"_run(\d+)", flags=re.I)[0].astype(float)
    for _, r in man[img_run != man.run].drop_duplicates(["subject", "run"]).iterrows():
        problems.append(f"{r.subject} model run {r.run} was fitted to {r.fitted_image}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man.to_csv(OUT_DIR / "beta_manifest.csv", index=False)
    print(f"Manifest: {len(man)} delay betas, {man.subject.nunique()} participants -> {OUT_DIR / 'beta_manifest.csv'}")
    print("Runs per participant:", man.groupby("subject").run.nunique().to_dict())
    print("Beta index per regressor (should be identical in every run):")
    print(man.groupby(["condition", "category"]).beta_index.agg(lambda x: sorted(set(x))).to_string())
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit("Fix the problems above before decoding.")
    return man


# ----------------------------------------------------------------------------- step 2: decoding
def make_classifier():
    return make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=10000, dual="auto"))


def loro_accuracy(clf, X, y, runs):
    yt, yp = [], []
    for tr, te in LeaveOneGroupOut().split(X, y, groups=runs):
        model = clone(clf).fit(X[tr], y[tr])
        yt.extend(y[te]); yp.extend(model.predict(X[te]))
    return accuracy_score(yt, yp)


def shuffle_within_runs(y, runs, rng):
    y = y.copy()
    for r in np.unique(runs):
        idx = np.where(runs == r)[0]
        y[idx] = rng.permutation(y[idx])
    return y


def permutation_p(clf, X, y, runs, obs, n, rng):
    null = np.array([loro_accuracy(clf, X, shuffle_within_runs(y, runs, rng), runs) for _ in range(n)])
    return (np.sum(null >= obs) + 1) / (n + 1)


def process_subject(subject, man_s):
    rng = np.random.default_rng(RANDOM_SEED)
    clf, out = make_classifier(), []
    for roi in ROI_NAMES:
        mask = ROIS_DIR / subject / f"{roi}.nii"
        if not mask.exists():
            print(f"  {subject}: mask missing {mask}")
            continue
        masker = NiftiMasker(mask_img=str(mask), standardize=False, detrend=False).fit()
        for cond in sorted(CONDITIONS):          # alphabetical, as in the published run (fixes the shuffle sequence)
            d = man_s[man_s.condition == cond].sort_values(["run", "category"])
            X = masker.transform(d.beta_file.tolist())
            y, runs = d.category.values.copy(), d.run.values
            ok = np.isfinite(X).all(0) & (X.std(0) > 0)      # drop voxels outside the brain mask (NaN) or constant
            X = X[:, ok]
            if SHUFFLE_LABELS:
                y = shuffle_within_runs(y, runs, rng)
            acc = loro_accuracy(clf, X, y, runs)
            p = permutation_p(clf, X, y, runs, acc, N_PERMUTATIONS, rng) if N_PERMUTATIONS else np.nan
            out.append(dict(subject=subject, roi=roi, condition=cond, accuracy=acc, p_value=p, n_voxels=int(ok.sum())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shuffle", action="store_true", help="label-shuffle control")
    ap.parse_args()
    man = build_manifest()
    res = Parallel(n_jobs=N_CORES, verbose=5)(
        delayed(process_subject)(s, man[man.subject == s]) for s in sorted(man.subject.unique()))
    df = pd.DataFrame([r for sub in res for r in sub])
    df.to_csv(OUT_DIR / "decoding_accuracy.csv", index=False)
    print(f"\nSaved {len(df)} rows -> {OUT_DIR / 'decoding_accuracy.csv'}")
    print((100 * df.groupby(["roi", "condition"]).accuracy.mean().unstack()).round(1).to_string())
