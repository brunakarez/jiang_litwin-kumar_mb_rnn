"""Absolute paths to the repository folders, so scripts work from any directory."""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = root / "src"
scripts = src / "scripts"
results = src / "results"  # generated outputs: train_<stamp>/, eval_<stamp>/, reports
raw = src / "raw"
