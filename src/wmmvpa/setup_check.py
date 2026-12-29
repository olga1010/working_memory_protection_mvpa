#!/usr/bin/env python3
"""
Check your setup before running the analysis: reads config.yaml and inspects your files, but analyses and
changes nothing. Takes seconds to a few minutes (it opens every SPM.mat).

Checks
  - config.yaml: valid, and every path set (no /path/to/... placeholders) and existing
  - Python packages installed
  - onset files: for every participant and run, 14 conditions, 24 delay trials, onsets within one run
  - ROI masks: all 14 per participant
  - first-level models (if step 1 has been run): number of run folders, SPM.mat present, 21 columns and
    21 beta images, delay regressors are betas 1-6
  - results already present for each later step

Usage (from the repository folder):  python scripts/00_check_setup.py
"""
import importlib
import json
import re
import sys
from pathlib import Path

N_FAIL = 0


def report(ok, what, detail=""):
    global N_FAIL
    N_FAIL += ok is False
    tag = {True: "PASS", False: "FAIL", None: "info"}[ok]
    print(f"  [{tag}] {what}" + (f"  ({detail})" if detail else ""))


def short(items, n=5):
    items = list(items)
    return ", ".join(map(str, items[:n])) + (f" ... (+{len(items) - n} more)" if len(items) > n else "")


def main():
    print("config.yaml")
    try:
        from .config import CFG, CONFIG_FILE, ROI_NAMES, DECODING_DIR, SHUFFLED_DIR, CROSSNOBIS_DIR, STATS_DIR, n_runs
    except SystemExit as e:
        report(False, "config.yaml readable", str(e))
        sys.exit(1)
    report(True, "config.yaml is valid", str(CONFIG_FILE))
    paths = {}
    for key in ["data_root", "onsets_dir", "rois_dir", "outputs"]:
        v = CFG["paths"].get(key, "")
        if v.startswith("/path/to") and key == "onsets_dir":
            report(None, "paths.onsets_dir not set", "only needed for step 1 and the simulations")
        elif v.startswith("/path/to"):
            report(False, f"paths.{key} set", "still the placeholder")
        elif not Path(v).expanduser().exists():
            report(False, f"paths.{key} exists", v)
        else:
            report(True, f"paths.{key}", v)
            paths[key] = Path(v).expanduser()
    subjects = CFG["subjects"]
    report(None, f"{len(subjects)} participants in config", short(subjects, 4))

    print("\nPython packages")
    missing = []
    for mod in ["numpy", "pandas", "scipy", "sklearn", "nilearn", "nibabel", "joblib", "pingouin", "statsmodels",
                "matplotlib"]:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    report(not missing, "required packages installed", f"missing: {missing} -> pip install -e ."
           if missing else f"Python {sys.version.split()[0]}")
    if missing:
        print("\nInstall the missing packages, then run this check again.")
        sys.exit(1)
    import numpy as np
    import pandas as pd

    if "onsets_dir" in paths:
        print("\nOnset files")
        conds = ({f"encoding_{c}" for c in ("tool", "animal")}
                 | {f"{e}_{k}_{c}" for e in ("delay", "probe") for k in ("passive", "easy", "hard")
                    for c in ("tool", "animal")})
        bad, n_files = [], 0
        for s in subjects:
            n = int(s.split("-")[1])
            for run in range(1, n_runs(s) + 1):
                f = paths["onsets_dir"] / f"S{n}" / f"S{n}_run{run}_threeEpoch_designMatrix.csv"
                if not f.exists():
                    bad.append(f"{s} run {run}: missing"); continue
                n_files += 1
                d = pd.read_csv(f)
                if not {"condition", "onset", "duration"} <= set(d.columns):
                    bad.append(f"{f.name}: columns {list(d.columns)}"); continue
                nd = d.condition.str.startswith("delay_").sum()
                if set(d.condition) != conds:
                    bad.append(f"{f.name}: conditions differ")
                if nd != 24:
                    bad.append(f"{f.name}: {nd} delay trials")
                if d.onset.min() < 0 or d.onset.max() > 420:
                    bad.append(f"{f.name}: onsets {d.onset.min():.0f}-{d.onset.max():.0f} s")
        report(not bad, f"{n_files} onset files: 14 conditions, 24 delays, onsets within a run", short(bad))
        design = CFG.get("simulation_design_subject", "S20")
        report(bool(list((paths["onsets_dir"] / design).glob("*_threeEpoch_designMatrix.csv"))),
               f"onset files for the simulation design participant ({design})")

    if "rois_dir" in paths:
        print("\nROI masks")
        bad = [f"{s}: {r}" for s in subjects for r in ROI_NAMES if not (paths["rois_dir"] / s / f"{r}.nii").exists()]
        report(not bad, f"all {len(ROI_NAMES)} masks for every participant", f"missing {short(bad)}" if bad else "")

    if "data_root" in paths:
        print("\nFirst-level models")
        from scipy.io import loadmat
        func, prefix = CFG["func_folder"], CFG["model_folder_prefix"]
        found = {s: sorted((paths["data_root"] / s / func).glob(prefix + "*")) for s in subjects}
        if not any(found.values()):
            report(None, f"no {prefix}* folders yet in data_root/sub-XX/{func}/ (fine if step 1 has not been run)")
            epi = [s for s in subjects if not list((paths["data_root"] / s / func).glob("rar*_bold_run*.nii"))]
            report(not epi, "preprocessed EPIs (rar*_bold_run*.nii) for every participant", f"missing: {short(epi)}"
                   if epi else "")
        else:
            bad_count = [f"{s}: {len(v)} (expected {n_runs(s)})" for s, v in found.items() if len(v) != n_runs(s)]
            report(not bad_count, "number of model folders per participant", short(bad_count))
            bad, n_models = [], 0
            for s, folders in found.items():
                for m in folders:
                    n_models += 1
                    spm_file = m / "SPM.mat"
                    if not spm_file.exists():
                        bad.append(f"{s}/{m.name}: no SPM.mat"); continue
                    try:
                        spm = loadmat(spm_file, struct_as_record=False, squeeze_me=True)["SPM"]
                        names = [str(x) for x in np.atleast_1d(spm.xX.name)]
                    except Exception as e:                     # noqa: BLE001 - report any unreadable file
                        bad.append(f"{s}/{m.name}: SPM.mat unreadable ({type(e).__name__})"); continue
                    if len(names) != 21:
                        bad.append(f"{s}/{m.name}: {len(names)} columns")
                    if len(list(m.glob("beta_*.nii"))) != 21:
                        bad.append(f"{s}/{m.name}: {len(list(m.glob('beta_*.nii')))} beta images")
                    if not all(re.match(r"^Sn\(1\)\s+delay_", nm) for nm in names[:6]):
                        bad.append(f"{s}/{m.name}: betas 1-6 are not the delay regressors")
            report(not bad, f"{n_models} models: SPM.mat, 21 columns, 21 betas, delay = betas 1-6", short(bad))

    if "outputs" in paths:
        print("\nResults present (step: file)")
        p = paths["outputs"]
        for step, f in [("2a", p / DECODING_DIR / "decoding_accuracy.csv"),
                        ("2a --shuffle", p / SHUFFLED_DIR / "decoding_accuracy.csv"),
                        ("2b", p / CROSSNOBIS_DIR / "crossnobis_distance.csv"),
                        ("3", p / STATS_DIR / "N_all" / "summary_contrasts.csv")]:
            if f.exists():
                d = pd.read_csv(f) if f.suffix == ".csv" else None
                extra = ""
                if d is not None and "subject" in d.columns:
                    miss = sorted(set(subjects) - set(d.subject))
                    extra = f"{d.subject.nunique()} participants" + (f"; missing {short(miss)}" if miss else "")
                    report(not miss, f"step {step}: {f.relative_to(p)}", extra)
                else:
                    report(None, f"step {step}: {f.relative_to(p)} present")
            else:
                report(None, f"step {step}: not run yet ({f.relative_to(p)})")

    print("\n" + ("SETUP OK" if not N_FAIL else f"{N_FAIL} PROBLEM(S) - fix them before running the analysis"))
    sys.exit(1 if N_FAIL else 0)
