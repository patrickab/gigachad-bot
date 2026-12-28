"""Records what the app's Python processes measure, as JSON lines that `perf/store.py` reads.

- Consumes: `GIGACHAD_PERF_INSTANCE` (which instance this is, unset: nothing is recorded) and `GIGACHAD_PERF_DIR`
- Provides: `raw/<UTC day>/<process>-<pid>-<random>.jsonl` below `data_dir()`, one `PerfRecord` per line. `perf/recorder.ts`
  writes the same records: a change of the format belongs into both
- Off until `start_recording`: until then every call only runs the measured code
- What an agent's browser causes is recorded as instance `agent`, outside a preview. No process is started as `agent`
- Recording never raises or blocks: a call appends to a bounded buffer, a thread writes it about once a second. What does
  not fit or cannot be written is dropped and counted, with a warning for the first loss and the total at the end
- Standard library only. The app imports it through `lib.foundation.perf`
"""

import asyncio
import atexit
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
from time import perf_counter
from typing import Literal, NamedTuple, NotRequired, TypedDict, get_args

Instance = Literal["production", "dev", "preview"]
Outcome = Literal["ok", "not_modified", "refused", "error", "cancelled"]
Detail = Mapping[str, str | int | float | bool]
type DetailValue = str | int | float | bool | Sequence[DetailValue] | Mapping[str, DetailValue]

INSTANCE_VARIABLE = "GIGACHAD_PERF_INSTANCE"
DIRECTORY_VARIABLE = "GIGACHAD_PERF_DIR"
CHECKOUT = Path(__file__).resolve().parents[1]
FLUSH_INTERVAL_SECONDS = 1.0
MAX_BUFFERED_RECORDS = 20_000
COMMIT_LENGTH = 12
GIT_TIMEOUT_SECONDS = 5
TRACE_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,64}")

log = logging.getLogger(__name__)


class PerfRecord(TypedDict):
    """One line of a raw file. `ms` and `bytes` are sums when `count` is given; `ms` leaves out awaited model time."""

    at: str
    instance: Instance | Literal["agent"]
    commit: str
    area: str
    name: str
    ms: NotRequired[float]
    bytes: NotRequired[int]
    count: NotRequired[int]
    outcome: Outcome
    trace: NotRequired[str]
    detail: NotRequired[dict[str, DetailValue]]


class _Event(NamedTuple):
    """The arguments of one `record` call; the flush turns them into a line, so that the call stays cheap."""

    at: datetime
    area: str
    name: str
    ms: float | None
    bytes: int | None
    count: int
    outcome: Outcome
    trace: str | None
    detail: Mapping[str, DetailValue] | None
    is_agent: bool = False


@dataclass
class _Tally:
    last_at: datetime
    count: int = 0
    bytes: int = 0


class _TallyKey(NamedTuple):
    minute: datetime
    area: str
    name: str


@dataclass
class Action:
    """What one user action, such as a request, causes: `model_ms` is the time it waited for models."""

    trace: str
    _ended_wait_ms: float = field(default=0.0, init=False)
    _running_wait_starts: list[float] = field(default_factory=list, init=False)

    @property
    def model_ms(self) -> float:
        """The ended waits and what the running ones took so far; parallel waits add up."""
        return self._ended_wait_ms + sum(_milliseconds_since(started) for started in self._running_wait_starts)

    @contextmanager
    def waiting_for_model(self) -> Iterator[None]:
        """Count the block as model time."""
        started = perf_counter()
        self._running_wait_starts.append(started)
        try:
            yield
        finally:
            self._running_wait_starts.remove(started)
            self._ended_wait_ms += _milliseconds_since(started)


class _Recorder:
    """Buffers the events of this process and writes them from a thread of its own."""

    def __init__(self, process: str, instance: Instance, checkout: Path) -> None:
        self._instance: Instance = instance
        self._commit = _checkout_commit(checkout)
        self._raw_folder = data_dir() / "raw"
        self._file_name = f"{process}-{os.getpid()}-{secrets.token_hex(4)}.jsonl"
        self._lock = threading.Lock()
        self._events: list[_Event] = []
        self._tallies: dict[_TallyKey, _Tally] = {}
        self._lost_count = 0
        self._has_warned = False
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._flush_regularly, name="perf-recorder", daemon=True)
        self._thread.start()

    def add(self, event: _Event) -> None:
        with self._lock:
            if len(self._events) < MAX_BUFFERED_RECORDS:
                self._events.append(event)
            else:
                self._lost_count += 1

    def add_to_tally(self, area: str, name: str, byte_count: int) -> None:
        now = datetime.now(UTC)
        key = _TallyKey(now.replace(second=0, microsecond=0), area, name)
        with self._lock:
            tally = self._tallies.get(key)
            if tally is None:
                if len(self._tallies) >= MAX_BUFFERED_RECORDS:
                    self._lost_count += 1
                    return
                tally = self._tallies[key] = _Tally(now)
            tally.last_at = now
            tally.count += 1
            tally.bytes += byte_count

    def stop(self) -> None:
        self._stopping.set()
        self._thread.join()
        self._flush(includes_current_minute=True)
        if self._lost_count:
            log.warning("%d performance records were lost", self._lost_count)

    def _flush_regularly(self) -> None:
        while not self._stopping.wait(FLUSH_INTERVAL_SECONDS):
            self._flush(includes_current_minute=False)

    def _flush(self, *, includes_current_minute: bool) -> None:
        events = self._take_events(includes_current_minute=includes_current_minute)
        lines = [line for event in events if (line := self._line(event)) is not None]
        written_count = 0
        reason = "the buffer was full or a value is not valid JSON"
        try:
            if lines:
                self._append("".join(lines).encode())
            written_count = len(lines)
        except OSError as error:
            reason = str(error)
        with self._lock:
            self._lost_count += len(events) - written_count
            is_first_loss = self._lost_count > 0 and not self._has_warned
            self._has_warned = self._has_warned or is_first_loss
        if is_first_loss:
            log.warning("performance records are being lost: %s", reason)

    def _take_events(self, *, includes_current_minute: bool) -> list[_Event]:
        """Empty the buffer: its events and one for each tally whose minute is over."""
        current_minute = datetime.now(UTC).replace(second=0, microsecond=0)
        with self._lock:
            events, self._events = self._events, []
            finished = [key for key in self._tallies if includes_current_minute or key.minute != current_minute]
            tallies = [(key, self._tallies.pop(key)) for key in finished]
        for key, tally in tallies:
            events.append(_Event(tally.last_at, key.area, key.name, None, tally.bytes, tally.count, "ok", None, None))
        return events

    def _line(self, event: _Event) -> str | None:
        """The event's line, None when a value has no place in JSON, such as NaN."""
        try:
            return json.dumps(self._perf_record(event), allow_nan=False, separators=(",", ":")) + "\n"
        except (TypeError, ValueError, OverflowError):
            return None

    def _perf_record(self, event: _Event) -> PerfRecord:
        is_agent_instance = event.is_agent and self._instance != "preview"
        entry: PerfRecord = {
            "at": event.at.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "instance": "agent" if is_agent_instance else self._instance,
            "commit": self._commit,
            "area": event.area,
            "name": event.name,
            "outcome": event.outcome,
        }
        if event.ms is not None:
            entry["ms"] = round(event.ms, 3)
        if event.bytes is not None:
            entry["bytes"] = event.bytes
        if event.count != 1:
            entry["count"] = event.count
        if event.trace is not None:
            entry["trace"] = event.trace
        if event.detail:
            entry["detail"] = dict(event.detail)
        return entry

    def _append(self, data: bytes) -> None:
        """Append *data* whole or not at all: a disk that fills up leaves no half line for the next write to join."""
        day_folder = self._raw_folder / datetime.now(UTC).date().isoformat()
        day_folder.mkdir(parents=True, exist_ok=True)
        with (day_folder / self._file_name).open("ab", buffering=0) as file:
            size_before = file.tell()
            written = file.write(data)
            if written != len(data):
                file.truncate(size_before)
                raise OSError(f"wrote {written} of {len(data)} bytes to {file.name}")


_recorder: _Recorder | None = None
_current_action: ContextVar[Action | None] = ContextVar("perf_action", default=None)


def state_dir() -> Path:
    """The app's state folder on this machine, as `config.state_dir` answers it."""
    state_home = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state_home) / "gigachad-bot"


def data_dir() -> Path:
    """The folder all instances of this machine record into."""
    if configured := os.environ.get(DIRECTORY_VARIABLE):
        return Path(configured)
    return state_dir() / "perf"


def start_recording(process: str, instance: Instance | None = None, checkout: Path | None = None) -> None:
    """Record from now on, as *instance* or the one the environment names; without one recording stays off.

    - Takes the variable out of the environment, so that no child process records as this instance
    - The records carry the commit of *checkout*, by default the one this code lies in: a benchmark names the measured one
    """
    global _recorder
    variable = os.environ.pop(INSTANCE_VARIABLE, None)
    chosen = instance or variable
    if not chosen or _recorder is not None:
        return
    known_instance = next((known for known in get_args(Instance) if known == chosen), None)
    if known_instance is None:
        log.warning("performance recording is off: %r is none of the instances %s", chosen, ", ".join(get_args(Instance)))
        return
    _recorder = _Recorder(process, known_instance, checkout or CHECKOUT)
    atexit.register(stop_recording)


def stop_recording() -> None:
    """Write what is buffered and stop."""
    global _recorder
    stopped, _recorder = _recorder, None
    if stopped is None:
        return
    atexit.unregister(stop_recording)
    stopped.stop()


def is_recording() -> bool:
    """Whether records are kept: a caller whose record takes work to make asks first."""
    return _recorder is not None


def record(
    area: str,
    name: str,
    *,
    ms: float | None = None,
    bytes: int | None = None,
    count: int = 1,
    outcome: Outcome = "ok",
    trace: str | None = None,
    at: datetime | None = None,
    detail: Mapping[str, DetailValue] | None = None,
    is_agent: bool = False,
) -> None:
    """Record one event that ended *at*, by default now.

    Parameters
    ----------
    trace : str | None
        str -> this trace, left out when it is not a valid one
        None -> the current trace
    detail : Mapping[str, DetailValue] | None
        Read at the next flush: do not change it after the call.
    is_agent : bool
        An agent's browser caused the event: its instance is `agent` in place of `dev` or `production`.
    """
    recorder = _recorder  # another thread may stop recording during the call
    if recorder is None:
        return
    event_trace = current_trace() if trace is None else _valid_trace(trace)
    recorder.add(
        _Event(at or datetime.now(UTC), area, name, ms, bytes, count, outcome, event_trace, detail, is_agent)
    )


def tally(area: str, name: str, bytes: int) -> None:
    """Count a frequent event: one record per minute, area and name holds the sums."""
    recorder = _recorder  # as in `record`
    if recorder is not None:
        recorder.add_to_tally(area, name, bytes)


@contextmanager
def measure(area: str, name: str, *, detail: Detail | None = None) -> Iterator[dict[str, str | int | float | bool]]:
    """Record how long the block takes; what it puts into the yielded dict joins *detail*."""
    collected_detail = dict(detail or {})
    outcome: Outcome = "ok"
    started = perf_counter()
    try:
        yield collected_detail
    except (asyncio.CancelledError, GeneratorExit):
        outcome = "cancelled"
        raise
    except BaseException:
        outcome = "error"
        raise
    finally:
        record(area, name, ms=_milliseconds_since(started), outcome=outcome, detail=collected_detail)


@contextmanager
def model_wait(area: str, name: str) -> Iterator[None]:
    """`measure` a wait for a model, *area* starting with `model.`, and add it to the enclosing action."""
    waiting_action = _current_action.get()
    with waiting_action.waiting_for_model() if waiting_action else nullcontext(), measure(area, name):
        yield


@contextmanager
def action(trace: str | None) -> Iterator[Action]:
    """Make *trace* the current one for the block, a new one when it is None or invalid."""
    started_action = Action(_valid_trace(trace) or secrets.token_hex(8))
    enclosing_action = _current_action.get()
    _current_action.set(started_action)
    try:
        yield started_action
    finally:
        # Not `reset`: that raises when a streamed answer ends in another context than it began in.
        _current_action.set(enclosing_action)


def current_trace() -> str | None:
    """The trace of the enclosing action, also in a thread `asyncio.to_thread` started."""
    current_action = _current_action.get()
    return current_action.trace if current_action else None


def _valid_trace(trace: str | None) -> str | None:
    return trace if trace is not None and TRACE_PATTERN.fullmatch(trace) else None


def _milliseconds_since(started: float) -> float:
    return (perf_counter() - started) * 1000


def _checkout_commit(checkout: Path) -> str:
    """The commit *checkout* is on, `unknown` in an export without `.git`."""
    if not (checkout / ".git").exists():  # git would answer with a repository further up
        return "unknown"
    command = ["git", "-C", str(checkout), "rev-parse", "HEAD"]
    try:
        answer = subprocess.run(command, capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return answer.stdout.strip()[:COMMIT_LENGTH]
