"""
Settings for every step, read from config.yaml in the repository root.

    from wmmvpa.config import CFG, path
    DATA = path("data_root")                   # stops with a clear message if still /path/to/... or missing
    OUT = path("outputs", must_exist=False)

The environment variable MVPA_CONFIG points to another config file (the pipeline test uses this).
"""
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]                 # src/wmmvpa/ -> repository root
CONFIG_FILE = Path(os.environ.get("MVPA_CONFIG", ROOT / "config.yaml"))


def _load():
    if not CONFIG_FILE.exists():
        hint = (f"\nCopy config.example.yaml to config.yaml and fill in your paths:\n"
                f"  cp {ROOT / 'config.example.yaml'} {ROOT / 'config.yaml'}"
                if CONFIG_FILE == ROOT / "config.yaml" else "")
        sys.exit(f"Config file not found: {CONFIG_FILE}{hint}")
    try:
        cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        sys.exit(f"{CONFIG_FILE} is not valid YAML: {e}\n"
                 "Common causes: a tab instead of spaces, or a value containing ': ' without quotes.")
    if not isinstance(cfg, dict) or "paths" not in cfg:
        sys.exit(f"{CONFIG_FILE} has no 'paths:' section")
    cfg.setdefault("runs_exceptions", {})
    cfg["runs_exceptions"] = cfg["runs_exceptions"] or {}
    return cfg


CFG = _load()
SUBJECTS = [str(s) for s in CFG["subjects"]]
FUNC = str(CFG["func_folder"])
MODEL_PREFIX = str(CFG["model_folder_prefix"])
N_CORES = int(CFG["n_cores"])

# Fixed parts of the analysis, shared by all steps
ROI_NAMES = ["rwEvDsMD_01_IPS_L", "rwEvDsMD_02_IPS_R", "rwEvDsMD_03_AIFO_R", "rwEvDsMD_04_AIFO_L",
             "rwEvDsMD_05_IFJ_R", "rwEvDsMD_06_IFJ_L", "rwEvDsMD_07_ACC", "rwEvDsMD_08_PM_R",
             "rwEvDsMD_09_PM_L", "rwEvDsMD_10_aIFS_R", "rwEvDsMD_11_pIFS_R", "rwEvDsMD_12_aIFS_L",
             "rwEvDsMD_13_pIFS_L", "V1_both_sides"]          # 13 MD regions + V1 (mask file names)

# Output folders inside paths.outputs
DECODING_DIR = "decoding_delay"                  # beta_manifest.csv, decoding_accuracy.csv
SHUFFLED_DIR = "decoding_delay_shuffled"         # label-shuffle control
CROSSNOBIS_DIR = "crossnobis_delay"              # crossnobis_distance.csv
STATS_DIR = "group_stats"                        # group statistics and figures
SIMULATIONS_DIR = "simulations"                  # leakage and power simulations


def path(key, must_exist=True):
    """A path from config.yaml ``paths:``, checked before use."""
    value = CFG["paths"].get(key)
    if value is None:
        sys.exit(f'{CONFIG_FILE.name} has no entry "{key}" under paths:')
    value = str(value)
    if value.startswith("/path/to"):
        sys.exit(f'Set paths: {key} in {CONFIG_FILE} (it is still the placeholder {value})')
    p = Path(value).expanduser()
    if must_exist and not p.exists():
        sys.exit(f'paths: {key} in {CONFIG_FILE.name} does not exist: {p}')
    return p


def n_runs(subject):
    return CFG["runs_exceptions"].get(subject, CFG["n_runs"])
