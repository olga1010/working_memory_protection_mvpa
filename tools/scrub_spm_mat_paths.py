#!/usr/bin/env python3
"""
Remove computer-specific absolute paths (which include your user name) from the SPM.mat files in the OpenNeuro
derivatives folder - the Python version of scrub_spm_mat_paths.m, for computers without MATLAB.

Works on the COPIES in <openneuro_dataset>/derivatives/three_epoch_glm only; never point it at your working models.

What it changes in every SPM.mat
  - every text value that is an absolute path (/Users/..., /home/..., C:\\...) -> the file name only
    (e.g. C:\\Users\\you\\MERTON_DATA\\sub-02\\func\\rarsub-02_bold_run1.nii,1 -> rarsub-02_bold_run1.nii,1)
  - SPM.swd -> '.'
  - fields named 'private' (MATLAB file-handle objects that hold a second copy of the full path) -> removed
The design matrix, betas and regressor names (SPM.xX, SPM.Vbeta) are unchanged.

Checks after writing, for every file
  - the file loads, with the same regressor names and number of betas as before;
  - no text value is still an absolute path or contains a private string (openneuro.private_strings in
    config.yaml, e.g. your user name).
If a check fails, that file is restored from its backup and reported.

Usage
  python tools/scrub_spm_mat_paths.py            # dry run: lists what would change, writes nothing
  python tools/scrub_spm_mat_paths.py --apply    # scrub (a backup SPM.mat.bak is kept next to each file
                                                 # until all checks pass, then removed)
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import loadmat, savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # the wmmvpa package
from wmmvpa.config import CFG, path   # all paths come from config.yaml

ABS_PATH = re.compile(r"^\s*(/|[A-Za-z]:[\\/]|\\\\)")      # /..., C:\..., C:/..., \\server\...
DROP_FIELDS = {"private"}


def basename(s):
    """File name of a path, keeping a ',N' volume suffix."""
    m = re.match(r"^(.*?)(,\d+)?\s*$", s)
    return re.split(r"[\\/]", m.group(1).rstrip("\\/"))[-1] + (m.group(2) or "")


class Scrubber:
    def __init__(self):
        self.changed, self.dropped, self.unknown = [], [], set()

    def text(self, s, where):
        if where == "SPM.swd":
            new = "."
        elif ABS_PATH.match(s):
            new = basename(s)
        else:
            return s
        if new != s:
            self.changed.append((where, s, new))
        return new

    def walk(self, x, where):
        if isinstance(x, str):
            return self.text(x, where)
        if sparse.issparse(x):                                  # MATLAB sparse matrix (e.g. SPM.Sess.U.u, SPM.xVi.V)
            return sparse.csc_matrix(x)                         # kept unchanged
        if isinstance(x, np.ndarray):
            if x.dtype.names:                                   # MATLAB struct (array)
                keep = [n for n in x.dtype.names if n not in DROP_FIELDS]
                self.dropped += [f"{where}.{n}" for n in x.dtype.names if n in DROP_FIELDS]
                out = np.empty(x.shape, dtype=[(n, object) for n in keep])
                for idx in np.ndindex(x.shape):
                    for n in keep:
                        out[idx][n] = self.walk(x[idx][n], f"{where}.{n}")
                return out
            if x.dtype.kind == "U":                             # char array / char matrix
                vals = [self.walk(str(v), where) for v in x.ravel()]
                return np.array(vals).reshape(x.shape) if vals else x
            if x.dtype == object:                               # cell array
                out = np.empty(x.shape, dtype=object)
                for idx in np.ndindex(x.shape):
                    out[idx] = self.walk(x[idx], where)
                return out
            return x                                            # numbers, logicals
        if isinstance(x, (int, float, complex, np.generic)) or x is None:
            return x
        self.unknown.add(f"{where}: {type(x).__name__}")      # MATLAB objects/function handles: dropped
        return np.array([])


def all_text(x, where="SPM"):
    """Every text value in a loaded structure, with its location."""
    if isinstance(x, str):
        yield where, x
    elif isinstance(x, np.ndarray):
        if x.dtype.names:
            for idx in np.ndindex(x.shape):
                for n in x.dtype.names:
                    yield from all_text(x[idx][n], f"{where}.{n}")
        elif x.dtype.kind == "U":
            for v in x.ravel():
                yield where, str(v)
        elif x.dtype == object:
            for v in x.ravel():
                yield from all_text(v, where)


def sparse_fields(x, where="SPM"):
    """Every sparse matrix in a loaded structure: location -> (shape, number of non-zeros, sum)."""
    out = {}
    if sparse.issparse(x):
        out[where] = (x.shape, x.nnz, round(float(x.sum()), 6))
    elif isinstance(x, np.ndarray) and (x.dtype.names or x.dtype == object):
        for idx in np.ndindex(x.shape):
            if x.dtype.names:
                for n in x.dtype.names:
                    out.update(sparse_fields(x[idx][n], f"{where}.{n}{list(idx)}"))
            else:
                out.update(sparse_fields(x[idx], f"{where}{list(idx)}"))
    return out


def design(spm):
    names = [str(v) for v in np.asarray(spm["xX"][0, 0]["name"]).ravel()]
    nbeta = np.asarray(spm["Vbeta"]).size
    return names, nbeta, sparse_fields(spm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the scrubbed files (default: dry run)")
    a = ap.parse_args()

    root = path("openneuro_dataset") / "derivatives" / "three_epoch_glm"
    private = [s for s in CFG.get("openneuro", {}).get("private_strings", []) if s]
    files = sorted(root.glob("sub-*/func/run-*/SPM.mat"))
    if not files:
        raise SystemExit(f"No SPM.mat files under {root} - run tools/build_openneuro_derivatives.py first.")
    print(f"{len(files)} SPM.mat files under {root}  ({'APPLY' if a.apply else 'dry run'})")

    failed = []
    for i, f in enumerate(files):
        try:
            spm = loadmat(f, mat_dtype=True)["SPM"]
        except NotImplementedError:
            raise SystemExit(f"{f} is a MATLAB v7.3 file, which this script cannot read: use scrub_spm_mat_paths.m "
                             "on a computer with MATLAB instead.")
        names0, nbeta0, sparse0 = design(spm)
        sc = Scrubber()
        new = sc.walk(spm, "SPM")
        if i == 0 or not a.apply:
            print(f"\n{f.relative_to(root)}: {len(sc.changed)} paths shortened, fields removed: "
                  f"{sorted(set(d.split('[')[0] for d in sc.dropped)) or 'none'}; "
                  f"{len(sparse0)} sparse matrices kept")
            for where, old, nw in sc.changed[:3]:
                print(f"    {where}: {old}  ->  {nw}")
            if sc.unknown:
                print(f"    MATLAB objects dropped: {sorted(sc.unknown)[:3]}")
        if not a.apply:
            if i >= 1:
                print("\n(dry run shows the first two files)")
                break
            continue

        bak = f.with_suffix(".mat.bak")
        shutil.copy2(f, bak)
        try:
            savemat(f, {"SPM": new}, do_compression=True, long_field_names=True)
            spm2 = loadmat(f, mat_dtype=True)["SPM"]
            names1, nbeta1, sparse1 = design(spm2)
            problems = []
            if names1 != names0 or nbeta1 != nbeta0:
                problems.append("regressor names or number of betas changed")
            if sparse1 != sparse0:
                problems.append("sparse matrices (e.g. SPM.Sess.U.u, SPM.xVi.V) changed")
            for where, s in all_text(spm2):
                if ABS_PATH.match(s):
                    problems.append(f"absolute path left in {where}: {s}")
                if any(p.lower() in s.lower() for p in private):
                    problems.append(f"private string left in {where}: {s}")
            if problems:
                raise RuntimeError("; ".join(problems[:3]))
            bak.unlink()
        except Exception as e:                                  # noqa: BLE001 - restore on any failure
            shutil.move(bak, f)
            failed.append(f"{f.relative_to(root)}: {e}")

    if a.apply:
        print(f"\nScrubbed {len(files) - len(failed)} of {len(files)} files" +
              ("" if not failed else " - FAILED (restored unchanged):\n  " + "\n  ".join(failed)))
        sys.exit(1 if failed else 0)
    print("\nNothing written. Run with --apply to scrub.")


if __name__ == "__main__":
    main()
