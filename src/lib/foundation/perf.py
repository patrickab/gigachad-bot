"""The app's way to the performance recorder, `perf/recorder.py` at the repository's root, whose names it hands on.

The recorder lies outside `src/` because benchmarks and reports use it without the app. This module puts the root on the
import path, first: a worktree on the main checkout's `.venv` would else load the main checkout's recorder.
"""

from pathlib import Path
import sys

_REPOSITORY = str(Path(__file__).resolve().parents[3])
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
