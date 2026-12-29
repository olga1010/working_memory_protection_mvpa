#!/usr/bin/env python3
"""
Step 8 - leakage and power simulations (Supplementary Figures S1, S2).

  python scripts/08_simulate_leakage_and_power.py                    # both parts (~20-30 min)
  python scripts/08_simulate_leakage_and_power.py --part leakage
  python scripts/08_simulate_leakage_and_power.py --part power --groups 100
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # use the package without installing it
from wmmvpa import simulations

if __name__ == "__main__":
    simulations.main()
