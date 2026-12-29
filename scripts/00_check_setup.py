#!/usr/bin/env python3
"""
Step 0 - check config.yaml, your files and the Python packages before running anything.
Analyses and changes nothing.

  python scripts/00_check_setup.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import setup_check

if __name__ == "__main__":
    setup_check.main()
