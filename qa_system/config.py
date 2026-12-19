"""Runtime configuration.

Switching from the synthetic demo data to real (anonymized) college data is a
configuration change only: point ``data_dir`` at the folder that holds the real
files (same schema, see README) and, if the column names differ, fill in
``column_map``.  No code needs to change.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"

DEFAULT_CONFIG = {
    "data_dir": "data/synthetic",   # folder with bylaws.json, students.csv, ...
    "anonymize_ids": False,         # hash student ids on load (use for real data)
    "salt": "change-this-salt",     # salt for the id hash
    "column_map": {},               # {"enrollments": {"student_id": "STU_NO"}, ...}
    "seed": 42,
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    env_dir = os.environ.get("QA_DATA_DIR")
    if env_dir:
        cfg["data_dir"] = env_dir
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def resolve_dir(cfg: dict) -> Path:
    p = Path(cfg["data_dir"])
    return p if p.is_absolute() else ROOT / p
