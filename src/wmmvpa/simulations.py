#!/usr/bin/env python3
"""
Simulations with the real trial timings of the three-epoch GLM.

A. LEAKAGE   Can category information from the target (encoding period) leak into the delay betas when the
             true haemodynamic response peaks later than SPM's canonical HRF?
             Ground truth: category information ONLY during encoding (none in delay or probe).
             The data are generated with a shifted HRF and fitted with the canonical HRF, exactly like the
             real first-level model; delay betas are then decoded as in the real analysis.

B. POWER     If engagement truly weakened the delay-period category pattern, how often would the group
             engagement contrast detect it (two-tailed p < .05, N participants)?  With and without leakage.

Simulated data: per participant, V voxels; one random category pattern per category (tool/animal); a
category-free evoked response per epoch x condition; white Gaussian noise. First-level model as in SPM:
14 conditions (canonical HRF, microtime resolution 48 / onset 1), high-pass DCT 128 s, constant; OLS. Decoding: LinearSVC
(C = 1), z-scored within training runs, leave-one-run-out - as in decoding.py.

Usage
  python scripts/08_simulate_leakage_and_power.py                 # both parts (~20-30 min on 2 cores)
  python scripts/08_simulate_leakage_and_power.py --part leakage
  python scripts/08_simulate_leakage_and_power.py --part power --groups 100
Outputs (simulations/): leakage_simulation.csv/.png, power_simulation.csv/.png
"""
import argparse
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gamma, ttest_1samp
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
import matplotlib as mpl
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
from .config import CFG, path, SIMULATIONS_DIR, N_CORES as _N_CORES
_S = CFG["simulation_design_subject"]
ONSETS = str(path("onsets_dir") / _S / f"{_S}_run*_threeEpoch_designMatrix.csv")   # one participant's runs = the design
OUT = path("outputs", must_exist=False) / SIMULATIONS_DIR
TR, FMRI_T, FMRI_T0, HPF = 1.825, 48, 1, 128      # as in the SPM models (onset bin 1 = slice-timing reference, 24 ms)
N_SUBJECTS = 22
N_VOXELS = 300
N_CORES = _N_CORES
# A. leakage: HRF latency shifts (s, + = later than canonical) x category amplitude in the encoding period
LEAK_SHIFTS = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
LEAK_AMPS = [0.2, 0.25, 0.35]
# B. power: (HRF shift, encoding amplitude, delay amplitude in passive) per scenario; engagement effect =
#    proportional weakening of the delay pattern in easy and hard
POWER_SCENARIOS = {"no leakage": (0.0, 0.18, 0.06),
                   "leakage (HRF +1.5 s)": (1.5, 0.20, 0.04)}   # chosen so overall delay accuracy is similar
POWER_EFFECTS = {"none": 0.0, "small (−17%)": 1 / 6, "medium (−33%)": 1 / 3}
# ============================================================

DT = TR / FMRI_T
CONDS = ["passive", "easy", "hard"]


def load_runs(pattern):
    files = sorted(glob.glob(pattern), key=lambda f: int(re.search(r"_run(\d+)", f).group(1)))
    if not files:
        raise SystemExit(f"No onset files found: {pattern}")
    runs = [pd.read_csv(f) for f in files]
    names = list(dict.fromkeys(runs[0].condition))
    return runs, names


RUNS, NAMES = load_runs(ONSETS)
NSCAN = [int(np.ceil((d.onset.max() + d.duration.max() + 20) / TR)) for d in RUNS]


def hrf(shift=0.0, length=32):
    """SPM canonical HRF with response and undershoot delayed by `shift` s."""
    u = np.arange(0, int(np.ceil(length / DT)) + 1)
    h = gamma.pdf(u, 6 + shift, scale=1 / DT) - gamma.pdf(u, 16 + shift, scale=1 / DT) / 6
    return h / h.sum()


def design(df, h, n):
    cols = []
    for nm in NAMES:
        u = np.zeros(n * FMRI_T + 2000)
        for o, d in zip(df.onset[df.condition == nm], df.duration[df.condition == nm]):
            a = int(round(o / DT)); b = max(a + 1, int(round((o + d) / DT))); u[a:b] = 1
        cols.append(np.convolve(u, h)[: len(u)][np.arange(n) * FMRI_T + FMRI_T0 - 1])
    return np.column_stack(cols)


def dct(n):
    k = int(np.trunc(2 * n * TR / HPF + 1)); t = np.arange(n)
    return np.column_stack([np.cos(np.pi * (2 * t + 1) * j / (2 * n)) for j in range(1, k)])


PINV = [np.linalg.pinv(np.column_stack([design(d, hrf(0), n), dct(n), np.ones(n)])) for d, n in zip(RUNS, NSCAN)]
TRUE_X = {}


def true_design(shift):
    if shift not in TRUE_X:
        TRUE_X[shift] = [design(d, hrf(shift), n) for d, n in zip(RUNS, NSCAN)]
    return TRUE_X[shift]


def loro(X, y, runs):
    clf = make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=10000, dual="auto")); ok = 0
    for r in np.unique(runs):
        clf.fit(X[runs != r], y[runs != r]); ok += (clf.predict(X[runs == r]) == y[runs == r]).sum()
    return ok / len(y)


def participant(shift, enc_amp, delay_amp, rng):
    """delay_amp: dict condition -> amplitude of the category pattern in the delay period."""
    pat = {c: rng.standard_normal(N_VOXELS) for c in ("tool", "animal")}
    key = {nm: nm.rsplit("_", 1)[0] for nm in NAMES}                 # e.g. delay_easy (shared by both categories)
    common = {k: 1.0 + 0.5 * rng.standard_normal(N_VOXELS) for k in set(key.values())}
    B = []
    for nm in NAMES:
        b = common[key[nm]].copy(); cat = nm.split("_")[-1]
        if nm.startswith("encoding"): b += enc_amp * pat[cat]
        if nm.startswith("delay"):    b += delay_amp[nm.split("_")[1]] * pat[cat]
        B.append(b)
    B = np.array(B); betas = []
    for ri, (Xt, P, n) in enumerate(zip(true_design(shift), PINV, NSCAN)):
        Y = Xt @ B + rng.standard_normal((n, N_VOXELS))
        bh = P @ Y
        betas += [(ri, nm, bh[j]) for j, nm in enumerate(NAMES)]
    out = {}
    e = [(r, nm.split("_")[1], b) for r, nm, b in betas if nm.startswith("encoding")]
    out["encoding"] = loro(np.array([b for *_, b in e]), np.array([c for _, c, _ in e]), np.array([r for r, *_ in e]))
    for k in CONDS:
        s = [(r, nm.split("_")[2], b) for r, nm, b in betas if nm.startswith(f"delay_{k}_")]
        out[k] = loro(np.array([b for *_, b in s]), np.array([c for _, c, _ in s]), np.array([r for r, *_ in s]))
    out["delay"] = np.mean([out[k] for k in CONDS])
    return out


# ------------------------------------------------------------ A. leakage
def leakage():
    jobs = [(s, a, i) for s in LEAK_SHIFTS for a in LEAK_AMPS for i in range(N_SUBJECTS)]
    res = Parallel(n_jobs=N_CORES)(delayed(lambda s, a, i: dict(shift=s, amp=a, **participant(
        s, a, dict.fromkeys(CONDS, 0.0), np.random.default_rng(1000 + i))))(*j) for j in jobs)
    R = pd.DataFrame(res)
    T = R.groupby(["shift", "amp"]).agg(encoding=("encoding", "mean"), delay=("delay", "mean"),
                                        delay_sem=("delay", lambda x: x.std(ddof=1) / np.sqrt(len(x)))).reset_index()
    T[["encoding", "delay", "delay_sem"]] *= 100
    T.round(2).to_csv(OUT / "leakage_simulation.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for a, g in T.groupby("amp"):
        ax.errorbar(g["shift"], g.delay, yerr=1.96 * g.delay_sem, marker="o", ms=4, capsize=2, lw=1.4,
                    label=f"encoding accuracy {g.encoding.min():.0f}–{g.encoding.max():.0f}%")
    ax.axhline(50, color="#333", lw=1, ls="--")
    ax.set_xlabel("True HRF peak relative to canonical (s)"); ax.set_ylabel("Delay decoding accuracy (%)")
    ax.set_title("Category information only during encoding", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False); fig.savefig(OUT / "leakage_simulation.png"); fig.savefig(OUT / "leakage_simulation.pdf")
    print("\nA. LEAKAGE (no category information in the delay; % accuracy)")
    print(T.round(2).to_string(index=False))


# ------------------------------------------------------------ B. power
def power(n_groups):
    def group(sc, ef, g):
        shift, enc, dl = POWER_SCENARIOS[sc]; w = POWER_EFFECTS[ef]
        amps = dict(passive=dl, easy=dl * (1 - w), hard=dl * (1 - w))
        acc = [participant(shift, enc, amps, np.random.default_rng(10_000 * g + i)) for i in range(N_SUBJECTS)]
        eng = np.array([(a["easy"] + a["hard"]) / 2 - a["passive"] for a in acc])
        t = ttest_1samp(eng, 0)
        return dict(scenario=sc, effect=ef, group=g, mean_delay=100 * np.mean([a["delay"] for a in acc]),
                    engagement=100 * eng.mean(), p=t.pvalue, detected=bool(t.pvalue < .05 and eng.mean() < 0))
    jobs = [(s, e, g) for s in POWER_SCENARIOS for e in POWER_EFFECTS for g in range(n_groups)]
    R = pd.DataFrame(Parallel(n_jobs=N_CORES)(delayed(group)(*j) for j in jobs))
    R.to_csv(OUT / "power_simulation_groups.csv", index=False)
    T = R.groupby(["scenario", "effect"], sort=False).agg(mean_delay_accuracy=("mean_delay", "mean"),
                                                          engagement_pts=("engagement", "mean"),
                                                          power=("detected", "mean")).reset_index()
    T.round(3).to_csv(OUT / "power_simulation.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(POWER_EFFECTS)); wd = 0.36
    for i, (sc, g) in enumerate(T.groupby("scenario", sort=False)):
        ax.bar(x + (i - 0.5) * wd, 100 * g.power, wd, label=sc, color=["#1f4e79", "#c0504d"][i])
    ax.axhline(5, color="#333", lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(list(POWER_EFFECTS)); ax.set_ylabel(f"Detected, % of {n_groups} studies")
    ax.set_xlabel("True engagement effect on the delay pattern")
    ax.set_title(f"Power of the engagement contrast (N = {N_SUBJECTS})", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False); fig.savefig(OUT / "power_simulation.png"); fig.savefig(OUT / "power_simulation.pdf")
    print(f"\nB. POWER ({n_groups} simulated studies per cell)")
    print(T.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["leakage", "power", "both"], default="both")
    ap.add_argument("--groups", type=int, default=100, help="simulated studies per power cell")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 240, "savefig.bbox": "tight"})
    print(f"Design: {len(RUNS)} runs from {ONSETS}; {N_SUBJECTS} participants x {N_VOXELS} voxels per simulation")
    if a.part in ("leakage", "both"): leakage()
    if a.part in ("power", "both"): power(a.groups)
    print(f"\nsaved -> {OUT}/")
