#!/usr/bin/env python3
"""
Build BIDS-derivatives folders for OpenNeuro from the first-level models, ROI masks and onset files.

    OUT_ROOT/derivatives/
      three_epoch_glm/
        dataset_description.json, README.md
        sub-02/func/run-1/   SPM.mat, beta_0001.nii ... beta_0021.nii, mask.nii, ResMS.nii, RPV.nii
                 sub-02_run-1_desc-threeEpoch_events.tsv     (onset, duration, trial_type: the GLM's input)
      rois/
        dataset_description.json, README.md
        sub-02/        rwEvDsMD_01_IPS_L.nii ... V1_both_sides.nii   (in each participant's EPI space)

The layout is the one the analysis code reads, so anyone can start at step 2 by setting in config.yaml:
    data_root = .../derivatives/three_epoch_glm, func_folder = func, model_folder_prefix = run-,
    rois_dir  = .../derivatives/rois

Whole model folders are copied, so every SPM.mat stays with its betas. Run numbers are taken from the
trailing number of each model folder name (e.g. SPM_Run3 -> run 3), never from sort order.

Checks before copying (the script stops on any failure):
  - every participant has N_RUNS model folders, each with SPM.mat and EXPECTED_BETAS beta images;
  - every participant has all ROI masks;
  - every onset file has the 14 three-epoch conditions, DELAYS_PER_RUN delay trials and onsets within one run
    (guards against onset files that accumulated several participants' runs).
After copying, every file is checked by size.

1. Set the paths in config.yaml and run with DRY_RUN = True: it lists what it would write and the total size.
2. Set DRY_RUN = False and run again.
3. SPM.mat files contain the absolute paths of the computer they were made on (including your user name).
   Run tools/scrub_spm_mat_paths.m on OUT_ROOT/derivatives/three_epoch_glm before uploading.
4. Copy the derivatives/ folder into your local copy of the OpenNeuro dataset and upload a new version
   (OpenNeuro CLI: openneuro upload --dataset dsXXXXXX /path/to/dataset). Cite the new snapshot's DOI.
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd

# ============================================================
# SETTINGS
# ============================================================
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # the wmmvpa package
from wmmvpa.config import CFG, path, SUBJECTS as _SUBJECTS, FUNC, MODEL_PREFIX   # all paths come from config.yaml
DATA_ROOT = path("data_root")                          # paths and sample: config.yaml
MODEL_PATTERN = MODEL_PREFIX + "*"
FUNC_FOLDER = FUNC
ROIS_DIR = path("rois_dir")
ONSETS_DIR = path("onsets_dir")
OUT_ROOT = path("openneuro_dataset")                   # derivatives/ is created inside it
SUBJECTS = _SUBJECTS
RUNS_PER_SUBJECT = CFG.get("runs_exceptions", {})
N_RUNS = CFG["n_runs"]
EXPECTED_BETAS = 21                                    # 6 delay + 2 encoding + 6 probe + 6 motion + constant
DELAYS_PER_RUN = 24
MAX_ONSET_S = 420                                      # longest plausible onset within one run
RUN_LABEL = "run-{run}"                                # model folders: run-1 ... (model_folder_prefix "run-")
SOURCE_DOI = CFG["openneuro"]["source_doi"]
CODE_URL = CFG["openneuro"]["code_url"]
DRY_RUN = True
OVERWRITE = False
# ============================================================

CONDITIONS = ({f"encoding_{c}" for c in ("tool", "animal")}
              | {f"{e}_{k}_{c}" for e in ("delay", "probe") for k in ("passive", "easy", "hard") for c in ("tool", "animal")})


def run_number(folder):
    m = re.search(r"(\d+)$", folder.name)
    if not m:
        raise SystemExit(f"Cannot read a run number from {folder}")
    return int(m.group(1))


def onset_file(sub, run):
    n = int(sub.split("-")[1])
    return ONSETS_DIR / f"S{n}" / f"S{n}_run{run}_threeEpoch_designMatrix.csv"


def check_onsets(path):
    d = pd.read_csv(path)
    d.columns = [c.strip().lower() for c in d.columns]
    problems = []
    if not {"condition", "onset", "duration"} <= set(d.columns):
        return None, [f"columns {list(d.columns)}"]
    if set(d.condition) != CONDITIONS:
        problems.append(f"conditions differ: missing {sorted(CONDITIONS - set(d.condition))}, "
                        f"extra {sorted(set(d.condition) - CONDITIONS)}")
    n_delay = d.condition.str.startswith("delay_").sum()
    if n_delay != DELAYS_PER_RUN:
        problems.append(f"{n_delay} delay trials (expected {DELAYS_PER_RUN})")
    if d.onset.max() > MAX_ONSET_S or d.onset.min() < 0:
        problems.append(f"onsets {d.onset.min():.1f}-{d.onset.max():.1f} s")
    events = d[["onset", "duration", "condition"]].rename(columns={"condition": "trial_type"}).sort_values("onset")
    return events, problems


def collect():
    jobs, events, problems = [], [], []
    for sub in SUBJECTS:
        n_runs = RUNS_PER_SUBJECT.get(sub, N_RUNS)
        models = sorted((DATA_ROOT / sub / FUNC_FOLDER).glob(MODEL_PATTERN), key=run_number)
        if len(models) != n_runs:
            problems.append(f"{sub}: {len(models)} model folders (expected {n_runs})")
        for m in models:
            run = run_number(m)
            betas = list(m.glob("beta_*.nii"))
            if not (m / "SPM.mat").exists() or len(betas) != EXPECTED_BETAS:
                problems.append(f"{sub} {m.name}: SPM.mat {'present' if (m / 'SPM.mat').exists() else 'MISSING'}, "
                                f"{len(betas)} betas (expected {EXPECTED_BETAS})")
            out = OUT_ROOT / "derivatives" / "three_epoch_glm" / sub / "func" / RUN_LABEL.format(run=run)
            jobs.append((m, out))
            f = onset_file(sub, run)
            if not f.exists():
                problems.append(f"{sub} run {run}: onset file missing ({f})"); continue
            ev, p = check_onsets(f)
            problems += [f"{sub} run {run} onsets: {x}" for x in p]
            if ev is not None:
                events.append((ev, out / f"{sub}_{RUN_LABEL.format(run=run)}_desc-threeEpoch_events.tsv"))
        rois = sorted((ROIS_DIR / sub).glob("*.nii"))
        if not rois:
            problems.append(f"{sub}: no ROI masks in {ROIS_DIR / sub}")
        jobs.append((ROIS_DIR / sub, OUT_ROOT / "derivatives" / "rois" / sub))
    n_rois = {len(list((ROIS_DIR / s).glob("*.nii"))) for s in SUBJECTS}
    if len(n_rois) > 1:
        problems.append(f"participants have different numbers of ROI masks: {sorted(n_rois)}")
    return jobs, events, problems


def write_descriptions():
    glm = OUT_ROOT / "derivatives" / "three_epoch_glm"
    rois = OUT_ROOT / "derivatives" / "rois"
    common = {"BIDSVersion": "1.8.0", "DatasetType": "derivative", "SourceDatasets": [{"URL": SOURCE_DOI}]}
    (glm / "dataset_description.json").write_text(json.dumps({
        "Name": "Three-epoch first-level GLMs (encoding / delay / probe), one model per run", **common,
        "GeneratedBy": [{"Name": "SPM12", "Description": "scripts/01_first_level_glm.m", "CodeURL": CODE_URL}]}, indent=2))
    (glm / "README.md").write_text(
        "# Three-epoch first-level GLMs\n\n"
        "One SPM12 model per run on unsmoothed, slice-time-corrected (reference 24 ms) and realigned EPIs.\n"
        "21 columns: delay_{passive,easy,hard}_{tool,animal}, encoding_{tool,animal}, "
        "probe_{passive,easy,hard}_{tool,animal}, 6 motion parameters, constant.\n"
        "Canonical HRF, microtime resolution 48 / onset 1, 128 s high-pass filter, AR(1).\n"
        "The regressor of each beta is in SPM.mat (SPM.xX.name); do not rely on beta numbers.\n"
        "*_desc-threeEpoch_events.tsv: the onsets and durations (s) the model was built from.\n\n"
        "To run the analysis from here (steps 2-4 of the code), set in config.yaml:\n"
        '  "data_root": ".../derivatives/three_epoch_glm", "func_folder": "func", "model_folder_prefix": "run-",\n'
        '  "rois_dir": ".../derivatives/rois"\n'
        f"Code: {CODE_URL}\n")
    (rois / "dataset_description.json").write_text(json.dumps({
        "Name": "Participant-space ROI masks: 13 multiple-demand regions and BA17", **common,
        "GeneratedBy": [{"Name": "SPM12", "Description": "inverse normalisation of the Fedorenko et al. (2013) MD "
                                                        "parcels and BA17 to each participant's EPI space"}]},
        indent=2))
    (rois / "README.md").write_text(
        "# ROI masks\n\n13 multiple-demand parcels (Fedorenko et al., 2013) and BA17 (Rorden, 2007), "
        "inverse-normalised to each participant's EPI space (rwEvDsMD_*.nii, V1_both_sides.nii). "
        "Used to extract voxel patterns for decoding and crossnobis.\n")


def size_ok(src, dst):
    files = [src] if src.is_file() else [f for f in src.rglob("*") if f.is_file()]
    for f in files:
        g = dst if src.is_file() else dst / f.relative_to(src)
        if not g.exists() or g.stat().st_size != f.stat().st_size:
            return False
    return True


def main():
    jobs, events, problems = collect()
    if problems:
        print("Problems found - nothing written:")
        print("\n".join(f"  {p}" for p in problems))
        raise SystemExit(1)
    size = sum(f.stat().st_size for src, _ in jobs for f in src.rglob("*") if f.is_file())
    print(f"{len(SUBJECTS)} participants, {sum('func' in str(d) for _, d in jobs)} models, "
          f"{len(events)} events files, {size / 1e9:.2f} GB")
    if DRY_RUN:
        for src, dst in jobs[:3] + [(None, e[1]) for e in events[:2]]:
            print(f"  would write: {dst.relative_to(OUT_ROOT)}" + (f"   <- {src}" if src else ""))
        print("  ...\nDRY RUN - nothing written. Set DRY_RUN = False to build the folders.")
        return
    free = shutil.disk_usage(OUT_ROOT if OUT_ROOT.exists() else OUT_ROOT.parent).free
    if free < size * 1.05:
        raise SystemExit(f"Not enough space: {free / 1e9:.1f} GB free, {size / 1e9:.1f} GB needed")
    for src, dst in jobs:
        if dst.exists() and not OVERWRITE:
            print(f"  skip (exists): {dst.relative_to(OUT_ROOT)}"); continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        if not size_ok(src, dst):
            raise SystemExit(f"Copy check failed: {src} -> {dst}")
    for ev, path in events:
        ev.to_csv(path, sep="\t", index=False, float_format="%.4f")
    write_descriptions()
    print("Done. Now remove local paths from the SPM.mat copies:\n"
          "  python tools/scrub_spm_mat_paths.py --apply      (or scrub_spm_mat_paths.m in MATLAB)")


if __name__ == "__main__":
    main()
