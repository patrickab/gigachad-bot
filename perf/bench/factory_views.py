"""Measures the first read of what the factory's Plans view and its task board load for a repository.

- Read-only, and without `If-None-Match`, so each answer comes whole, as on a page's first load
- The reads repeat `FACTORY_VIEWS` of `src/frontend/lib/client/state/factoryViews.ts` and the `foldEnded` that
  `brainstormReader.ts` beside it adds: change them together
- The table shows each view with its reads sent at once, and each read alone, which tells the slow one of a view
"""

import json
from pathlib import Path

from perf.bench.common import Read, Results, backend_parser, main_checkout, measured_backend


def main() -> None:
    parser = backend_parser(__doc__, runs=5)
    parser.add_argument("--repo", type=Path, help="whose plans and tasks are read (default: this repository's main checkout)")
    arguments = parser.parse_args()
    backend = measured_backend(parser, arguments)
    repo = str(arguments.repo or main_checkout())

    plans = factory_read("brainstorm.get", {"repo": repo, "foldEnded": True})
    tasks = factory_read("tasks.list", {"repo": repo, "rows": True})
    waves = factory_read("waves.list", {"repo": repo, "parts": ["waveRows"]})
    reads_by_variant = {
        "plans_view": [plans, tasks],
        "task_board": [tasks, waves],
        "plans_alone": [plans],
        "tasks_alone": [tasks],
        "waves_alone": [waves],
    }

    results = Results("factory_views")
    for _ in range(arguments.runs):
        for variant, reads in reads_by_variant.items():
            answers = backend.read_together(reads)
            results.add(variant, ms=answers.ms, bytes=answers.bytes)
    results.print_table(f"the first read of the factory's views for {repo}")


def factory_read(action: str, params: dict[str, str | bool | list[str]]) -> Read:
    return Read("/api/factory/read", {"action": action, "params": json.dumps(params)})


if __name__ == "__main__":
    main()
