# The behaviour bends, the code holds

Analysis code for:

> Leticevscaia, O., & Feredoes, E. (2026). *The behaviour bends, the code holds: category information in the multiple-demand network across graded interruption of working memory.* Preprint.DOI: https://doi.org/10.64898/2026.11.03.763342

Participants held a picture of a tool or an animal in working memory while doing an interrupting digit task of
varying demand (passive, easy, hard) during fMRI. Category information in delay-period activity was measured in
13 multiple-demand (MD) regions and early visual cortex (V1) with SVM decoding and crossnobis distance, and tested
for effects of **engagement** with the interrupter ((easy + hard)/2 − passive) and its **demand** (hard − easy).

- **Data:** raw MRI and behavioural data on OpenNeuro (BIDS): `https://doi.org/10.18112/openneuro.ds009096.v1.0.0`,
  with first-level models, events and ROI masks in `derivatives/` (see *Start from the OpenNeuro derivatives*).
- **Results:** per-participant decoding accuracies and crossnobis distances, and the main tables, in [`results/`](results/);
  the paper's figures in [`figures/`](figures/).

---

## Repository

```
config.example.yaml    paths and study settings (copy to config.yaml)
pyproject.toml         package and dependencies
scripts/               00 check … 09 collect outputs: run in order
src/wmmvpa/            the analysis code (config, decoding, crossnobis, stats, summary, figures, simulations)
tools/                 copy models between computers; build and clean the OpenNeuro derivatives
tests/                 pipeline test on a small fake dataset
figures/               figures used in the paper
results/               per-participant results and main tables
```

| Step | Script | What it does |
|---|---|---|
| 0 | `00_check_setup.py` | checks `config.yaml`, packages, onset files, ROI masks and models; analyses nothing |
| 1 | `01_first_level_glm.m` | three-epoch GLM per run (MATLAB + SPM12) |
| 2 | `02_decode_category.py` | beta manifest + SVM decoding of the delay betas (`--shuffle`: label-shuffle control) |
| 3 | `03_crossnobis_distance.py` | crossnobis distance from the same betas |
| 4 | `04_roi_tests.py` | per-ROI tests, decoding and crossnobis |
| 5 | `05_selected_regions_summary.py` | ROI selection, summary across MD regions, mixed models, robustness grid |
| 6 | `06_figures.py` | Figures 3, 4 and 5 |
| 7 | `07_label_shuffle_control.py` | label-shuffle control (needs step 2 with `--shuffle`) |
| 8 | `08_simulate_leakage_and_power.py` | leakage and power simulations (Supplementary Figures S1, S2) |
| 9 | `09_collect_outputs.py` | copies figures into `figures/` and tables into `results/` |

All outputs are written to `paths.outputs`; step 9 copies the ones that belong in the repository.

---

## Reproduce

**1. Environment** (Python ≥ 3.9; MATLAB R2021a + SPM12 for step 1 only):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

**2. Settings:** copy the example config and fill in your paths.

```bash
cp config.example.yaml config.yaml
```

| Key | What to put there |
|---|---|
| `paths.data_root` | data folder with `sub-XX/<func_folder>/` (preprocessed EPIs, `rp_*.txt`, model folders) |
| `paths.onsets_dir` | onset files `S<n>/S<n>_run<r>_threeEpoch_designMatrix.csv` (step 1 and the simulations) |
| `paths.rois_dir` | ROI masks `sub-XX/rwEvDsMD_*.nii`, `V1_both_sides.nii` |
| `paths.outputs` | where all outputs are written |
| `paths.openneuro_dataset`, `paths.copy_*` | only for the tools |
| `func_folder`, `model_folder_prefix` | folder inside `sub-XX` (`func`) and model folder names (`SPM_Run` → `SPM_Run1` …) |
| `subjects`, `n_runs`, `runs_exceptions` | the sample (22 participants, 8 runs each) |
| `robustness_exclude` | participant left out in the robustness analysis (`sub-20`) |
| `simulation_design_subject`, `n_cores` | trial timings for the simulations (`S20`); CPU cores |

Use full paths; on Windows write them with forward slashes (`C:/Users/you/MERTON_DATA`). Keep the file's simple
format (`key: value`, two-space indentation, lists in `[ ]`), because MATLAB reads it too. `config.yaml` is
ignored by git, so your paths stay private.

**3. Test, then run** (from the repository folder):

```bash
python tests/test_pipeline.py          # ~1 min, fake data: checks your installation
python scripts/00_check_setup.py       # checks your real files

matlab -batch "run('scripts/01_first_level_glm.m')"   # or run it from the MATLAB editor
python scripts/02_decode_category.py
python scripts/02_decode_category.py --shuffle
python scripts/03_crossnobis_distance.py
python scripts/04_roi_tests.py
python scripts/05_selected_regions_summary.py
python scripts/06_figures.py
python scripts/07_label_shuffle_control.py
python scripts/08_simulate_leakage_and_power.py       # ~20-30 min
python scripts/09_collect_outputs.py
```

**Robustness (Supplementary Table S1):** repeat steps 4–6 with `--exclude sub-20` (the participant whose recall
accuracy fell just below the exclusion threshold); output goes to `group_stats/without_sub-20/`, and ROI selection
is repeated in that sample.

### Start from the OpenNeuro derivatives

To skip preprocessing and the GLM (no MATLAB needed), download `derivatives/` and set in `config.yaml`:

```yaml
paths:
  data_root: /where/you/saved/derivatives/three_epoch_glm
  rois_dir: /where/you/saved/derivatives/rois
  outputs: /where/outputs/should/go
func_folder: func
model_folder_prefix: run-
```

Then run `00_check_setup.py` and continue at step 2.

### Start from the per-participant results

To reproduce only the statistics and figures, copy `results/decoding_accuracy.csv` into
`<outputs>/decoding_delay/` and `results/crossnobis_distance.csv` into `<outputs>/crossnobis_delay/`, then run steps 4–6.

---

## Methods in brief

**Preprocessing (SPM12, not scripted here).** Realignment to the mean functional image; slice-timing correction
with the acquisition time of each slice in ms (multiband factor 2), reference 24 ms after volume onset; reslicing;
**no smoothing**. Structural scans were co-registered and segmented/normalised for the inverse deformation, which
brought the 13 MD parcels of Fedorenko et al. (2013) and BA17 (MRIcron; Rorden, 2007) into each participant's EPI
space. The first-level microtime onset (`fmri_t0 = 1` of 48 bins, ≈ 0–38 ms) matches the 24 ms slice-timing reference.

**First-level model (step 1).** One model per run with 21 columns: 6 delay (`delay_{condition}_{category}`),
2 encoding, 6 probe, 6 motion parameters and a constant. Canonical HRF, 128 s high-pass filter, AR(1).

**Decoding (step 2).** Betas are labelled from each run's own `SPM.mat` (`SPM.xX.name` + `SPM.Vbeta`), never from
file names or positions, and listed in `beta_manifest.csv`. `LinearSVC(C = 1)`, z-scoring within the training set,
leave-one-run-out cross-validation.

**Crossnobis (step 3).** Cross-validated Mahalanobis distance between the tool and animal patterns of the same
betas; Ledoit–Wolf noise covariance from the training runs only.

**Statistics (steps 4–5).** 95% CIs from the t distribution; Cohen's dz; Bayes factors two-sided JZS (r = 0.707);
FDR over the 13 MD regions (V1 uncorrected); crossnobis summary values divided by each ROI's SD across
participants × conditions before averaging.

---

## Tools

- `tools/copy_first_level_models.py` copies model folders between computers or disks (whole folders, so each
  `SPM.mat` stays with its betas), with a dry run and a size check of every file.
- `tools/build_openneuro_derivatives.py` builds the BIDS `derivatives/` folders shared on OpenNeuro
  (`three_epoch_glm/`: each run's model and events; `rois/`: participant-space masks), after checking every model,
  mask and onset file. Dry run first.
- `tools/scrub_spm_mat_paths.py` (or `.m` in MATLAB) removes local paths from the shared `SPM.mat` copies and checks
  that no private string remains. Dry run first, then `--apply`.

## Citation

If you use this code, please cite the paper above. Questions: open an issue on this repository.

## Licence

[MIT](LICENSE) 
