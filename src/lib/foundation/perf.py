"""The performance recorder (`perf/recorder.py` at the repository's root) for the app's code."""

from pathlib import Path
import sys

_REPOSITORY = str(Path(__file__).resolve().parents[3])
# First on the path: a worktree on the main checkout's `.venv` would else load the main checkout's recorder.
if _REPOSITORY not in sys.path:
    sys.path.insert(0, _REPOSITORY)

from perf.recorder import (  # noqa: E402
    Action,
    Detail,
    DetailValue,
    Instance,
    Outcome,
    PerfRecord,
    action,
    current_trace,
    data_dir,
    is_recording,
    measure,
    model_wait,
    record,
    start_recording,
    stop_recording,
    tally,
)

__all__ = [
    "Action",
    "Detail",
    "DetailValue",
    "Instance",
    "Outcome",
    "PerfRecord",
    "action",
    "current_trace",
    "data_dir",
    "is_recording",
    "measure",
    "model_wait",
    "record",
    "start_recording",
    "stop_recording",
    "tally",
]
