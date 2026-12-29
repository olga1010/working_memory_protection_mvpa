#!/usr/bin/env python3
"""
Copy first-level SPM model folders between BIDS-style trees (e.g. to an external disk, and from there into the
data folder of another computer):

    copy_source/sub-02/func/SPM_Run3/   ->   copy_destination/sub-02/func/SPM_Run3/

Typical use, in two steps (set copy_source and copy_destination in config.yaml each time):
  computer A -> external disk     ONLY_EXISTING_SUBJECTS = False
  external disk -> computer B     ONLY_EXISTING_SUBJECTS = True   (destination = computer B's existing data folder)

Whole folders are copied (beta_*.nii, SPM.mat, mask.nii, ResMS.nii, RPV.nii ...): SPM.mat is what labels
the betas, so it must travel with them. Works on Windows, macOS and Linux.

1. Set copy_source and copy_destination in config.yaml.
2. Run once with DRY_RUN = True: it only lists what it would copy.
3. Set DRY_RUN = False and run again. Every copied file is checked by size afterwards.
   Folders that already exist at the destination are skipped (set OVERWRITE = True to replace them).
   With ONLY_EXISTING_SUBJECTS = True, subjects without a sub-XX/func folder at the destination are listed and
   left out, so a wrong DEST_ROOT cannot create a second tree.
"""
import re
import shutil
from pathlib import Path

# ============================================================
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # the wmmvpa package
from wmmvpa.config import path, FUNC, MODEL_PREFIX   # all paths come from config.yaml
SOURCE_ROOT = path("copy_source")                 # config.yaml
DEST_ROOT = path("copy_destination", must_exist=False)   # config.yaml
MODEL_PATTERN = MODEL_PREFIX + "*"              # model folders to copy (config.yaml: model_folder_prefix)
SUBFOLDER = FUNC                                 # config.yaml: func_folder
NEW_NAME = MODEL_PREFIX + "{run}"                 # same name at the destination
ONLY_EXISTING_SUBJECTS = False   # True = copy only into sub-XX/func folders that already exist at DEST_ROOT
DRY_RUN = True
OVERWRITE = False
# ============================================================


def run_number(folder):
    m = re.search(r"(\d+)$", folder.name)
    if not m:
        raise SystemExit(f"Cannot read a run number from {folder}")
    return int(m.group(1))


def check_copy(src, dst):
    """Every file in src exists in dst with the same size."""
    bad = []
    for f in src.rglob("*"):
        if f.is_file():
            g = dst / f.relative_to(src)
            if not g.exists() or g.stat().st_size != f.stat().st_size:
                bad.append(f.relative_to(src))
    return bad


def main():
    if not SOURCE_ROOT.is_dir():
        raise SystemExit(f"Source not found: {SOURCE_ROOT}")
    if not DRY_RUN and not DEST_ROOT.parent.exists():
        raise SystemExit(f"Destination drive/folder not found: {DEST_ROOT.parent} (is the disk connected?)")

    if ONLY_EXISTING_SUBJECTS and not DEST_ROOT.is_dir():
        raise SystemExit(f"Destination not found: {DEST_ROOT}")
    jobs, missing = [], []
    for sub in sorted(p for p in SOURCE_ROOT.glob("sub-*") if p.is_dir()):
        if ONLY_EXISTING_SUBJECTS and not (DEST_ROOT / sub.name / SUBFOLDER).is_dir():
            missing.append(sub.name); continue
        models = sorted((sub / SUBFOLDER).glob(MODEL_PATTERN), key=run_number)
        runs = [run_number(m) for m in models]
        if len(set(runs)) != len(runs):
            raise SystemExit(f"{sub.name}: two model folders with the same run number: {[m.name for m in models]}")
        for m in models:
            dst = DEST_ROOT / sub.name / SUBFOLDER / NEW_NAME.format(run=run_number(m))
            jobs.append((m, dst))
    if missing:
        print(f"Not at the destination, left out: {', '.join(missing)}")
    if not jobs:
        raise SystemExit(f"No folders matching {MODEL_PATTERN} under {SOURCE_ROOT}/sub-*/{SUBFOLDER}")

    size = sum(f.stat().st_size for m, _ in jobs for f in m.rglob("*") if f.is_file())
    print(f"{len(jobs)} model folders from {len({m.parent.parent for m, _ in jobs})} subjects, {size / 1e9:.1f} GB")
    if not DRY_RUN:
        free = shutil.disk_usage(DEST_ROOT.parent if not DEST_ROOT.exists() else DEST_ROOT).free
        if free < size * 1.05:
            raise SystemExit(f"Not enough space on the destination: {free / 1e9:.1f} GB free")

    done = skipped = 0
    for src, dst in jobs:
        label = f"{src.relative_to(SOURCE_ROOT)}  ->  {dst.relative_to(DEST_ROOT)}"
        if dst.exists() and not OVERWRITE:
            print(f"  skip (exists): {label}"); skipped += 1; continue
        if DRY_RUN:
            print(f"  would copy: {label}"); continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        bad = check_copy(src, dst)
        if bad:
            raise SystemExit(f"Copy check failed for {label}: {bad[:5]}")
        print(f"  copied: {label}"); done += 1

    print("\nDRY RUN - nothing was copied. Set DRY_RUN = False to copy." if DRY_RUN
          else f"\nDone: {done} copied and checked, {skipped} skipped.")


if __name__ == "__main__":
    main()
