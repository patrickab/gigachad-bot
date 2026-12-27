"""Measures opening a long session: the reads that must be answered before its conversation shows.

- Read-only. `newest_page` is what opening a session loads (`readThread` in
  `src/frontend/lib/client/state/liveThread.ts`), `whole_transcript` the same with every earlier turn
- The first run of a session whose agent rests is the slow one: the read of its context usage starts the agent
- Default session: the user's one with the largest session file in Pi's folder on this machine. A preview keeps its files
  elsewhere, so it needs `--thread`
"""

import argparse
from pathlib import Path

from perf.bench.common import Backend, Read, Results, backend_parser, measured_backend

# Not `PI_CODING_AGENT_DIR`: in an agent's shell it names the folder of that agent alone
SESSIONS_FOLDER = Path.home() / ".pi" / "agent" / "sessions"


def main() -> None:
    parser = backend_parser(__doc__, runs=10)
    parser.add_argument("--thread", metavar="ID", help="the session to open (default: the longest)")
    arguments = parser.parse_args()
    backend = measured_backend(parser, arguments)
    thread_id = arguments.thread or longest_thread(parser, backend)

    results = Results("open_session")
    for _ in range(arguments.runs):
        for variant, range_params in (("newest_page", {}), ("whole_transcript", {"whole": "true"})):
            answer = backend.read_together(opening_reads(thread_id, range_params))
            item_count = len(answer.responses[0].json()["items"])
            results.add(variant, ms=answer.ms, bytes=answer.bytes, detail={"items": item_count})
    results.print_table(f"opening session {thread_id}")


def opening_reads(thread_id: str, range_params: dict[str, str]) -> list[Read]:
    """The transcript first, then what is read beside it."""
    path = f"/api/threads/{thread_id}"
    others = [Read(path), Read(f"{path}/checkpoints"), Read(f"{path}/pending"), Read(f"{path}/context-usage")]
    return [Read(f"{path}/items", range_params), *others]


def longest_thread(parser: argparse.ArgumentParser, backend: Backend) -> str:
    # `<time>_<session id>.jsonl`
    size_by_session = {file.stem.rpartition("_")[2]: file.stat().st_size for file in SESSIONS_FOLDER.rglob("*.jsonl")}
    sizes = {
        thread["threadId"]: size_by_session[thread["harnessSessionId"]]
        for thread in backend.request("GET", "/api/threads").json()
        if thread["harnessSessionId"] in size_by_session
    }
    if not sizes:
        parser.error(f"no session of this backend has a file in {SESSIONS_FOLDER}: name one with --thread")
    return max(sizes, key=lambda thread_id: sizes[thread_id])


if __name__ == "__main__":
    main()
