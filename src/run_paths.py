"""Run and checkpoint locations shared by the training and playback commands."""

import os
from pathlib import Path

from mjlab.utils.os import get_checkpoint_path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_RUNS = _PROJECT_ROOT / "logs"


def experiment_log_dir(experiment: str) -> Path:
  runs = os.environ.get("LUWU_MJLAB_RUNS")
  base = Path(runs).expanduser().resolve() if runs else _DEFAULT_RUNS
  return base / "rsl_rl" / experiment


def find_checkpoint(log_dir: Path, experiment: str, run: str, checkpoint: str) -> Path:
  try:
    return get_checkpoint_path(log_dir, run, checkpoint)
  except ValueError:
    default = _DEFAULT_RUNS / "rsl_rl" / experiment
    if log_dir != default and log_dir == experiment_log_dir(experiment) and default.is_dir():
      return get_checkpoint_path(default, run, checkpoint)
    raise
