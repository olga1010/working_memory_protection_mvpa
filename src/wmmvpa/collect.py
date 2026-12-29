"""
Copy the paper's figures into figures/ and the per-participant results and key tables into results/ - the
folders of the repository that are tracked by git. Everything else stays in paths.outputs.

A file whose step has not been run yet is listed as missing instead of failing.
"""
import shutil

from .config import ROOT, path, DECODING_DIR, SHUFFLED_DIR, CROSSNOBIS_DIR, STATS_DIR, SIMULATIONS_DIR

FIGURES = {   # name in figures/  <-  file in outputs
    "fig3_decoding_forests.png": f"{STATS_DIR}/N_all/fig3_decoding_forests.png",
    "fig4_crossnobis_forests.png": f"{STATS_DIR}/N_all/fig4_crossnobis_forests.png",
    "fig5_selected_regions_summary.png": f"{STATS_DIR}/N_all/fig5_selected_regions_summary.png",
    "figS1_leakage_simulation.png": f"{SIMULATIONS_DIR}/leakage_simulation.png",
    "figS2_power_simulation.png": f"{SIMULATIONS_DIR}/power_simulation.png",
}
RESULTS = {   # name in results/  <-  file in outputs
    "decoding_accuracy.csv": f"{DECODING_DIR}/decoding_accuracy.csv",
    "crossnobis_distance.csv": f"{CROSSNOBIS_DIR}/crossnobis_distance.csv",
    "decoding_accuracy_shuffled_labels.csv": f"{SHUFFLED_DIR}/decoding_accuracy.csv",
    "decoding_roi_vs_null.csv": f"{STATS_DIR}/N_all/decoding_roi_vs_null.csv",
    "decoding_roi_contrasts.csv": f"{STATS_DIR}/N_all/decoding_roi_contrasts.csv",
    "crossnobis_roi_vs_null.csv": f"{STATS_DIR}/N_all/crossnobis_roi_vs_null.csv",
    "crossnobis_roi_contrasts.csv": f"{STATS_DIR}/N_all/crossnobis_roi_contrasts.csv",
    "summary_roi_selection.csv": f"{STATS_DIR}/N_all/summary_roi_selection.csv",
    "summary_contrasts.csv": f"{STATS_DIR}/N_all/summary_contrasts.csv",
    "summary_mixed_model.csv": f"{STATS_DIR}/N_all/summary_mixed_model.csv",
    "robustness_grid.csv": f"{STATS_DIR}/robustness/robustness_grid.csv",
    "shuffle_control.csv": f"{STATS_DIR}/N_all/shuffle_control.csv",
    "leakage_simulation.csv": f"{SIMULATIONS_DIR}/leakage_simulation.csv",
    "power_simulation.csv": f"{SIMULATIONS_DIR}/power_simulation.csv",
}


def main():
    deriv = path("outputs")
    missing = []
    for folder, files in [("figures", FIGURES), ("results", RESULTS)]:
        dest = ROOT / folder
        dest.mkdir(exist_ok=True)
        n = 0
        for name, src in files.items():
            if (deriv / src).exists():
                shutil.copy2(deriv / src, dest / name)
                n += 1
            else:
                missing.append(src)
        print(f"{folder}/: {n} of {len(files)} files copied")
    if missing:
        print("Not found (run the step that makes them first):\n  " + "\n  ".join(missing))
