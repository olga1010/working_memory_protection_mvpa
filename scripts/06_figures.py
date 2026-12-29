#!/usr/bin/env python3
"""
Step 6 - Figures 3 and 4 (per-ROI forest plots) and Figure 5 (selected-region summary).

  python scripts/06_figures.py
  python scripts/06_figures.py --exclude sub-20
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import figures_roi
from wmmvpa import figures_summary

if __name__ == "__main__":
    figures_roi.main()
    figures_summary.main()
