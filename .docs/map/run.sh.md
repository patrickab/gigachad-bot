# `run.sh`

Starts the whole development stack with one command: agent engine, genai-host, preview gate, backend, frontend.
Entry: Development stack

It prepares credentials and the Python dependencies once, starts the services through their own launchers and, when the backend ends, stops everything it started but the Pi engine's systemd unit.

Consumes:
- deploy/lib.sh, its address reader included, and the run-*.sh launchers beside it
- POSTGRES_PASSWORD_DEV; when missing it runs scripts/setup-postgres.sh, which asks before creating a database

Provides:
- The development app on localhost:2999 with its API on 127.0.0.1:8001
- The repository's git hooks switched on for every worktree

Invariants:
- The Python dependencies are synced before any service starts, and the launchers are told to skip their own Python sync, which would race this one
- The Pi engine starts before genai-host, and a unit that fails to start ends the run
- Cleanup stops only processes in this run's own cgroup: factory runners and the engine's unit live in others and survive
- Of the services it starts, only the backend ends the run by ending: genai-host and the frontend are started again instead

Facts:
- genai-host and the frontend are started again 5 s after a failure, or at once on status 75, with which they ask for a restart after a landing or a dependency change
- Leftovers of a killed run are cleared from the development ports of frontend, backend and C4 service before starting
- GIGACHAD_GENAI_HOST=0 and GIGACHAD_FACTORY=0 leave out genai-host and the preview gate
- Bash does not pass a termination signal on, so the process tree is recorded before the launchers are stopped; otherwise the Next server keeps its port

## Directory

- [`.`](../module-map.md)
