#!/usr/bin/env python3
"""
Step 2 - beta manifest + SVM decoding of category (tool vs animal) from the delay betas.

  python scripts/02_decode_category.py             # main analysis
  python scripts/02_decode_category.py --shuffle   # label-shuffle control (step 7 needs it)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import decoding

if __name__ == "__main__":
    decoding.main()
