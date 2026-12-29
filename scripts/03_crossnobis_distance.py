#!/usr/bin/env python3
"""
Step 3 - crossnobis distance between tool and animal patterns, from the betas of step 2.

  python scripts/03_crossnobis_distance.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import crossnobis

if __name__ == "__main__":
    crossnobis.main()
