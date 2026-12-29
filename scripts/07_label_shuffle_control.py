#!/usr/bin/env python3
"""
Step 7 - label-shuffle control: needs step 2 run with --shuffle.

  python scripts/07_label_shuffle_control.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import shuffle_control

if __name__ == "__main__":
    shuffle_control.main()
