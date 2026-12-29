#!/usr/bin/env python3
"""
Step 9 - copy the paper's figures into figures/ and the per-participant results and key
tables into results/ (the tracked folders of the repository).

  python scripts/09_collect_outputs.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import collect

if __name__ == "__main__":
    collect.main()
