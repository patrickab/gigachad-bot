"""Measures how long a new session takes until its agent is ready, with and without a spare thread to take over.

- A round starts one session with a title, which never gets a spare, and one without, which gets a spare if one fits.
  A session created before it was asked for was a spare: that alone decides the variant
- Each session is deleted, with its worktree, right after it was measured, also after a failure. Ctrl-C waits for that
- Sends no prompt: the list of commands is the cheapest answer that needs the running agent
- Counts as use of the folder: the backend then keeps a spare for it for up to 24 hours, as after any session started there
- A preview keeps no spares, so it only measures `without_spare`
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
import signal
from time import perf_counter, sleep

from perf.bench.common import Backend, Results, backend_parser, main_checkout, measured_backend, milliseconds_since

SPARE_WAIT_SECONDS = 15


def main() -> None:
    parser = backend_parser(__doc__, runs=5)
    parser.add_argument("--folder", type=Path, help="where the sessions start (default: this repository's main checkout)")
    parser.add_argument(
        "--spare-wait", type=float, default=SPARE_WAIT_SECONDS, metavar="SECONDS",
        help=f"time between rounds in which the backend prepares the next spare (default: {SPARE_WAIT_SECONDS})",
    )
    arguments = parser.parse_args()
    backend = measured_backend(parser, arguments)
    folder = arguments.folder or main_checkout()

    results = Results("session_start")
    spare_count = 0
    for round_number in range(arguments.runs):
        if round_number > 0:
            sleep(arguments.spare_wait)
        measure_start(backend, folder, results, title="Benchmark session_start")
        spare_count += measure_start(backend, folder, results, title=None)
    results.print_table(f"a new session in {folder} until its agent is ready")
    print(f"  {spare_count} of {arguments.runs} sessions that could take a spare got one")


def measure_start(backend: Backend, folder: Path, results: Results, title: str | None) -> bool:
    """Start one session, record its times and delete it; whether it was a spare."""
    body = {"cwd": str(folder)} | ({"title": title} if title else {})
    with interrupts_deferred():
        asked_at = datetime.now(UTC)
        started = perf_counter()
        thread = backend.request("POST", "/api/threads", body=body).json()
        create_ms = milliseconds_since(started)
        try:
            backend.request("GET", f"/api/threads/{thread['threadId']}/commands")
            ready_ms = milliseconds_since(started)
        finally:
            backend.request("DELETE", f"/api/threads/{thread['threadId']}")
    is_spare = datetime.fromisoformat(thread["createdAt"]) < asked_at
    variant = "with_spare" if is_spare else "without_spare"
    results.add(variant, ms=ready_ms, detail={"create_ms": round(create_ms), "titled": title is not None})
    return is_spare


@contextmanager
def interrupts_deferred() -> Iterator[None]:
    """Hold Ctrl-C and a termination back until the block ended: a request cut off leaves a session of unknown id."""
    received: list[int] = []
    previous_handlers = {
        number: signal.signal(number, lambda received_number, _frame: received.append(received_number))
        for number in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield
    finally:
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
        if received:
            signal.raise_signal(received[0])


if __name__ == "__main__":
    main()
