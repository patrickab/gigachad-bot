"""What the benchmarks share: which backend they measure, timed reads of it, and their results as records and a table.

- Consumes a running backend over HTTP, `deploy/addresses.json` and `perf/recorder.py`
- Provides `measured_backend` (from the command line), `Backend` and `Results` to the modules beside it
- The commit recorded is that of the checkout the measured backend runs in, not of the one the benchmark runs from.
  `ss` finds it: the backend's working folder is its checkout
- A failed request ends the benchmark: a table never mixes failures into its times
"""

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import statistics
import subprocess
from time import perf_counter
from typing import get_args

import httpx

from perf.recorder import Instance, record, start_recording

REPOSITORY = Path(__file__).resolve().parents[2]
ADDRESS_SECTIONS: Mapping[Instance, str] = {"dev": "development", "production": "production"}
REQUEST_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class Read:
    """A GET of the backend's API."""

    path: str
    params: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TimedAnswers:
    """What reads sent at the same time took until the last one was answered, and their bytes as sent."""

    responses: list[httpx.Response]
    ms: float
    bytes: int


class Backend:
    """The measured backend."""

    def __init__(self, url: str, instance: Instance, checkout: Path) -> None:
        self.url = url
        self.instance: Instance = instance
        self.checkout = checkout
        self._client = httpx.Client(base_url=url, timeout=REQUEST_TIMEOUT_SECONDS)

    def request(
        self, method: str, path: str, *, body: Mapping[str, object] | None = None, trace: str | None = None
    ) -> httpx.Response:
        """The answer; one that is no success raises with the backend's message. *trace* marks its performance records."""
        headers = {"X-Trace-Id": trace} if trace else None
        return _successful(self._client.request(method, path, json=body, headers=headers))

    def environment_variable(self, name: str) -> str | None:
        """The value the backend's process was started with."""
        process = _listening_process(httpx.URL(self.url).port)
        if process is None:
            raise SystemExit(f"found no process of yours listening at {self.url}")
        entries = (process / "environ").read_text().split("\0")
        variables = dict(entry.split("=", 1) for entry in entries if "=" in entry)
        return variables.get(name)

    def read_together(self, reads: Sequence[Read]) -> TimedAnswers:
        """Send *reads* at once, as a page does that opens a view."""
        with ThreadPoolExecutor(len(reads)) as senders:
            started = perf_counter()
            responses = list(senders.map(self._read, reads))
            ms = milliseconds_since(started)
        return TimedAnswers(responses, ms, sum(response.num_bytes_downloaded for response in responses))

    def _read(self, read: Read) -> httpx.Response:
        return _successful(self._client.get(read.path, params=read.params))


@dataclass
class _Variant:
    ms: list[float] = field(default_factory=list)
    bytes: list[int] = field(default_factory=list)


class Results:
    """The measurements of one benchmark: each is recorded at once, `print_table` shows them together."""

    def __init__(self, benchmark: str) -> None:
        self._area = f"bench.{benchmark}"
        self._variants: dict[str, _Variant] = {}

    def add(self, variant: str, *, ms: float, bytes: int | None = None, detail: Mapping[str, int | bool] | None = None) -> None:
        measured = self._variants.setdefault(variant, _Variant())
        measured.ms.append(ms)
        if bytes is not None:
            measured.bytes.append(bytes)
        record(self._area, variant, ms=ms, bytes=bytes, detail={"run": len(measured.ms), **(detail or {})})

    def print_table(self, compared: str) -> None:
        """The first run stands beside the percentiles because it often finds nothing cached."""
        print(f"{self._area}: {compared}")
        width = max(len(name) for name in self._variants)
        print(f"  {'variant':{width}}  runs   p50 ms   p95 ms  first ms  p50 KB")
        for name, measured in self._variants.items():
            size = f"{percentile(measured.bytes, 50) / 1000:8.1f}" if measured.bytes else f"{'-':>8}"
            print(
                f"  {name:{width}}  {len(measured.ms):4}  {percentile(measured.ms, 50):7.0f}  {percentile(measured.ms, 95):7.0f}"
                f"  {measured.ms[0]:8.0f}{size}"
            )


def percentile(values: Sequence[float], percent: int) -> float:
    """The value *percent* of *values* lie below, interpolated between the two nearest."""
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[percent - 1]


def milliseconds_since(started: float) -> float:
    return (perf_counter() - started) * 1000


def positive_integer(text: str) -> int:
    """An argparse type."""
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{number} is less than 1")
    return number


def backend_parser(description: str | None, *, runs: int) -> argparse.ArgumentParser:
    """The arguments every benchmark over HTTP takes; it adds its own and hands the parser to `measured_backend`."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instance", choices=get_args(Instance), help="what is measured (default: dev)")
    parser.add_argument("--backend", metavar="URL", help="its address (default: the instance's in deploy/addresses.json)")
    parser.add_argument("--checkout", type=Path, help="the checkout it runs from (default: the folder of its process)")
    parser.add_argument("--runs", type=positive_integer, default=runs, help=f"measurements per variant (default: {runs})")
    return parser


def measured_backend(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> Backend:
    """The backend *arguments* name, with recording started for it."""
    if arguments.backend and not arguments.instance:
        parser.error("--backend needs --instance, which the results are stored under")
    instance: Instance = arguments.instance or "dev"
    if instance == "preview" and not arguments.backend:
        parser.error("a preview has no fixed address: pass its backend's with --backend")
    url = arguments.backend or _default_url(instance)
    checkout = arguments.checkout or _checkout_of_listener(httpx.URL(url).port)
    if checkout is None:
        parser.error(f"found no process of yours listening at {url}: start it, or pass --checkout")
    start_recording("bench", instance, checkout)
    print(f"Measuring {instance} at {url}, running from {checkout}", flush=True)
    return Backend(url, instance, checkout)


def main_checkout() -> Path:
    """This repository's main checkout, also when the benchmark runs in one of its worktrees."""
    command = ["git", "-C", str(REPOSITORY), "rev-parse", "--path-format=absolute", "--git-common-dir"]
    return Path(subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()).parent


def default_page_url(instance: Instance) -> str:
    """Where the instance serves its page: production's backend does it itself."""
    return _default_url(instance, "frontend" if instance == "dev" else "backend")


def _default_url(instance: Instance, service: str = "backend") -> str:
    addresses = json.loads((REPOSITORY / "deploy" / "addresses.json").read_text(encoding="utf-8"))
    address = addresses[ADDRESS_SECTIONS[instance]][service]
    return f"http://{address['host']}:{address['port']}"


def _checkout_of_listener(port: int | None) -> Path | None:
    process = _listening_process(port)
    return (process / "cwd").readlink() if process else None


def _listening_process(port: int | None) -> Path | None:
    """The `/proc` folder of the process that listens on *port* of this machine; None without one of this user."""
    sockets = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], check=True, capture_output=True, text=True).stdout
    process = re.search(r"pid=(\d+)", sockets)
    return Path(f"/proc/{process[1]}") if process else None


def _successful(response: httpx.Response) -> httpx.Response:
    if not response.is_success:
        request = response.request
        raise SystemExit(f"{request.method} {request.url} answered {response.status_code}: {response.text[:300]}")
    return response
