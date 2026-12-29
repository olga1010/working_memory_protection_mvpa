#!/usr/bin/env python3
"""
End-to-end test of the Python pipeline on a small fake dataset. Needs no real data and changes nothing in your
config.yaml or data folders: everything is made in a temporary folder that is deleted at the end.

What it does
  1. Builds fake first-level models (SPM.mat + beta images) for 3 participants, ROI masks and onset files, with a
     category pattern planted in the delay betas.
  2. Runs scripts 02 (normal and --shuffle) and 03 on them.
  3. Builds fake result tables for 22 participants and runs scripts 04-07 and 09, including --exclude.
  4. Optionally (--with-simulations) runs a very small power simulation (script 08).
  5. Checks that every expected output exists and that the numbers make sense:
     planted pattern -> decoding well above chance and positive crossnobis distances;
     shuffled labels -> decoding near chance.

Usage (from the repository folder):
  python tests/test_pipeline.py
  python tests/test_pipeline.py --with-simulations     # adds ~1 min
  python tests/test_pipeline.py --keep                 # keep the temporary folder to look at the outputs

It does not test the MATLAB GLM: run that on one participant first (see README, Testing).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

RESULTS = []


def report(ok, what, detail=""):
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + (f"  ({detail})" if detail else ""))


def check_packages():
    print("\nPython packages")
    import importlib
    missing = []
    for mod in ["numpy", "pandas", "scipy", "sklearn", "nilearn", "nibabel", "joblib", "pingouin", "statsmodels",
                "matplotlib", "yaml"]:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    report(not missing, "all required packages import", f"missing: {missing}" if missing else sys.version.split()[0])
    if missing:
        sys.exit("Install them first:  pip install -e .")


def make_fake_imaging(root, subjects, roi_names, rng):
    import numpy as np
    import nibabel as nib
    from scipy.io import savemat
    shape, aff = (6, 6, 6), np.eye(4)
    names = ([f"Sn(1) delay_{k}_{c}*bf(1)" for k in ("passive", "easy", "hard") for c in ("tool", "animal")]
             + [f"Sn(1) encoding_{c}*bf(1)" for c in ("tool", "animal")]
             + [f"Sn(1) probe_{k}_{c}*bf(1)" for k in ("passive", "easy", "hard") for c in ("tool", "animal")]
             + [f"Sn(1) R{i}" for i in range(1, 7)] + ["Sn(1) constant"])
    for s in subjects:
        rd = root / "rois" / s
        rd.mkdir(parents=True)
        for r in roi_names:
            m = np.zeros(shape, np.uint8)
            m[1:5, 1:5, 1:5] = 1
            nib.save(nib.Nifti1Image(m, aff), rd / f"{r}.nii")
        pattern = {c: rng.normal(0, 1, shape) for c in ("tool", "animal")}
        for run in range(1, 9):
            md = root / "data" / s / "func" / f"SPM_Run{run}"
            md.mkdir(parents=True)
            for i, nm in enumerate(names):
                img = rng.normal(0, 1, shape)
                if nm.startswith("Sn(1) delay_"):
                    img += 0.6 * pattern["tool" if "_tool*" in nm else "animal"]
                nib.save(nib.Nifti1Image(img.astype(np.float32), aff), md / f"beta_{i + 1:04d}.nii")
            spm = {"xX": {"name": np.array(names, dtype=object)},
                   "Vbeta": np.array([{"fname": f"beta_{i + 1:04d}.nii"} for i in range(len(names))], dtype=object),
                   "xY": {"P": np.array([f"rar{s}_bold_run{run}.nii,1"], dtype=object)}, "nscan": 200}
            savemat(md / "SPM.mat", {"SPM": spm})


def make_fake_onsets(root, design_subject):
    import pandas as pd
    delays = [f"delay_{k}_{c}" for k in ("passive", "easy", "hard") for c in ("tool", "animal")]
    d = root / "onsets" / design_subject
    d.mkdir(parents=True)
    for run in range(1, 9):
        rows = []
        for t in range(24):
            c = delays[(t + run) % 6]
            b = 1 + 14 * t
            rows += [(f"encoding_{c.split('_')[-1]}", b, 2.0), (c, b + 2, 4.2), ("probe" + c[5:], b + 6.2, 3.0)]
        pd.DataFrame(rows, columns=["condition", "onset", "duration"]).to_csv(
            d / f"{design_subject}_run{run}_threeEpoch_designMatrix.csv", index=False)


def make_fake_tables(project, subjects, roi_names, rng, dirs):
    import pandas as pd
    for col, folder, fname, mu, sd in [("accuracy", dirs["dec"], "decoding_accuracy.csv", 0.56, 0.08),
                                       ("accuracy", dirs["shuf"], "decoding_accuracy.csv", 0.50, 0.08),
                                       ("crossnobis", dirs["cn"], "crossnobis_distance.csv", 0.30, 0.25)]:
        rows = [dict(subject=s, roi=r, condition=k, **{col: rng.normal(mu + (0.1 if r == "V1_both_sides" else 0), sd)})
                for s in subjects for r in roi_names for k in ("passive", "easy", "hard")]
        (project / folder).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(project / folder / fname, index=False)


def write_config(path, root, project, subjects, cores):
    import yaml
    cfg = yaml.safe_load((REPO / "config.example.yaml").read_text(encoding="utf-8"))
    cfg["paths"].update(data_root=str(root / "data"), onsets_dir=str(root / "onsets"), rois_dir=str(root / "rois"),
                        outputs=str(project))
    cfg.update(subjects=subjects, runs_exceptions={}, n_cores=cores, func_folder="func", model_folder_prefix="SPM_Run")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def run(script, args, config, timeout=1800):
    env = dict(os.environ, MVPA_CONFIG=str(config), MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    t = time.time()
    p = subprocess.run([sys.executable, str(REPO / script), *args], env=env, cwd=str((REPO / script).parent),
                       capture_output=True, text=True, timeout=timeout)
    ok = p.returncode == 0
    report(ok, f"{script} {' '.join(args)}".strip(), f"{time.time() - t:.0f} s")
    if not ok:
        print("      " + "\n      ".join((p.stdout + p.stderr).strip().splitlines()[-12:]))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-simulations", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    a = ap.parse_args()

    check_packages()
    import numpy as np
    import pandas as pd
    import os as _os
    import yaml
    _os.environ.setdefault("MVPA_CONFIG", str(REPO / "config.example.yaml"))     # the test never needs your config
    from wmmvpa.config import ROI_NAMES, DECODING_DIR, SHUFFLED_DIR, CROSSNOBIS_DIR, STATS_DIR, SIMULATIONS_DIR
    CFG = yaml.safe_load((REPO / "config.example.yaml").read_text(encoding="utf-8"))
    dirs = {"dec": DECODING_DIR, "shuf": SHUFFLED_DIR, "cn": CROSSNOBIS_DIR}
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="mvpa_test_"))
    print(f"\nTemporary test folder: {tmp}")
    try:
        # ---------------- 1-2. pattern analyses on fake imaging data
        print("\nPattern analyses (3 fake participants, planted category pattern)")
        subs3 = ["sub-91", "sub-92", "sub-93"]
        make_fake_imaging(tmp, subs3, ROI_NAMES, rng)
        make_fake_onsets(tmp, CFG.get("simulation_design_subject", "S20"))
        cfg_a = tmp / "config_imaging.yaml"
        write_config(cfg_a, tmp, tmp / "project_imaging", subs3, cores=2)
        (tmp / "project_imaging").mkdir()
        if run("scripts/02_decode_category.py", [], cfg_a):
            acc = pd.read_csv(tmp / "project_imaging" / DECODING_DIR / "decoding_accuracy.csv").accuracy.mean()
            report(acc > 0.8, "decoding finds the planted pattern", f"mean accuracy {acc:.0%}")
            man = pd.read_csv(tmp / "project_imaging" / DECODING_DIR / "beta_manifest.csv")
            report(len(man) == 3 * 8 * 6 and set(man.beta_index) == set(range(1, 7)),
                   "beta manifest: 6 delay betas per run, labelled from SPM.mat", f"{len(man)} rows")
        if run("scripts/02_decode_category.py", ["--shuffle"], cfg_a):
            acc = pd.read_csv(tmp / "project_imaging" / SHUFFLED_DIR / "decoding_accuracy.csv").accuracy.mean()
            report(0.35 < acc < 0.65, "shuffled labels give chance accuracy", f"mean accuracy {acc:.0%}")
        if run("scripts/03_crossnobis_distance.py", [], cfg_a):
            cn = pd.read_csv(tmp / "project_imaging" / CROSSNOBIS_DIR / "crossnobis_distance.csv")
            report((cn.crossnobis > 0).mean() > 0.9, "crossnobis distances positive for the planted pattern",
                   f"{(cn.crossnobis > 0).mean():.0%} positive")

        # ---------------- 3. group statistics on fake result tables (22 participants)
        print("\nGroup statistics and figures (fake results, 22 participants)")
        subs22 = CFG["subjects"]
        proj = tmp / "project_stats"
        make_fake_tables(proj, subs22, ROI_NAMES, rng, dirs)
        cfg_b = tmp / "config_stats.yaml"
        write_config(cfg_b, tmp, proj, subs22, cores=2)
        excl = CFG.get("robustness_exclude", ["sub-20"])
        for script in ["04_roi_tests.py", "05_selected_regions_summary.py", "06_figures.py",
                       "07_label_shuffle_control.py"]:
            run(f"scripts/{script}", [], cfg_b)
        run("scripts/04_roi_tests.py", ["--exclude", *excl], cfg_b)
        out = proj / STATS_DIR / "N_all"
        expected = ["decoding_roi_vs_null.csv", "decoding_roi_contrasts.csv", "crossnobis_roi_vs_null.csv",
                    "crossnobis_roi_contrasts.csv", "summary_roi_selection.csv", "summary_contrasts.csv",
                    "summary_mixed_model.csv", "fig3_decoding_forests.png", "fig4_crossnobis_forests.png",
                    "fig5_selected_regions_summary.png", "shuffle_control.csv"]
        missing = [f for f in expected if not (out / f).exists()]
        report(not missing, "all expected statistics and figure files written", f"missing: {missing}" if missing else "")
        report((proj / STATS_DIR / "robustness" / "robustness_grid.csv").exists(), "robustness grid written")
        report((proj / STATS_DIR / f"without_{'_'.join(excl)}" / "decoding_roi_contrasts.csv").exists(),
               f"--exclude {' '.join(excl)} output written")

        # ---------------- 4. simulations (optional)
        if a.with_simulations:
            print("\nSimulations (tiny run)")
            if run("scripts/08_simulate_leakage_and_power.py", ["--part", "power", "--groups", "2"],
                   cfg_a, timeout=3600):
                report((tmp / "project_imaging" / SIMULATIONS_DIR / "power_simulation.csv").exists(),
                       "power simulation output written")
    finally:
        if a.keep:
            print(f"\nOutputs kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    n_fail = RESULTS.count(False)
    print(f"\n{'ALL TESTS PASSED' if not n_fail else f'{n_fail} TEST(S) FAILED'} ({len(RESULTS)} checks)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
