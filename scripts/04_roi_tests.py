#!/usr/bin/env python3
"""
Step 4 - per-ROI group statistics for decoding and crossnobis (vs null; engagement and demand).

  python scripts/04_roi_tests.py
  python scripts/04_roi_tests.py --exclude sub-20    # robustness sample
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import roi_tests

if __name__ == "__main__":
    roi_tests.main()
