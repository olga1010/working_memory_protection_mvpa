# Results

Copied here from `paths.outputs` by `scripts/09_collect_outputs.py`.

**Per-participant results** (the inputs to all statistics and figures):
- `decoding_accuracy.csv` — decoding accuracy per participant × ROI × condition
- `crossnobis_distance.csv` — crossnobis distance per participant × ROI × condition
- `decoding_accuracy_shuffled_labels.csv` — the same with shuffled labels (label-shuffle control)

**Main tables** (N = 22):
- `decoding_roi_vs_null.csv`, `decoding_roi_contrasts.csv`, `crossnobis_roi_vs_null.csv`,
  `crossnobis_roi_contrasts.csv` — per-ROI tests
- `summary_roi_selection.csv`, `summary_contrasts.csv`, `summary_mixed_model.csv` — summary across the selected MD regions
- `robustness_grid.csv` — both measures × N = 22 / 21
- `shuffle_control.csv`, `leakage_simulation.csv`, `power_simulation.csv` — validity checks
