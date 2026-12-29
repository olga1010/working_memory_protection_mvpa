#!/usr/bin/env python3
"""
Step 5 - ROI selection, summary across the MD regions carrying category information,
mixed models, all-MD category information, decoding-crossnobis agreement, robustness grid.

  python scripts/05_selected_regions_summary.py
  python scripts/05_selected_regions_summary.py --exclude sub-20
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import summary

if __name__ == "__main__":
    summary.main()
