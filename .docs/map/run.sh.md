# `run.sh`

Starts the whole development stack with one command: agent engine, genai-host, preview gate, backend, frontend.
Entry: Development stack

It prepares credentials and dependencies once, starts the services through their own launchers and stops everything it started when the backend or the frontend ends.

Consumes:
- deploy/lib.sh and the run-*.sh launchers beside it
- POSTGRES_PASSWORD_DEV; when missing it runs scripts/setup-postgres.sh, which asks before creating a database

Provides:
- The development app on localhost:2999 with its API on 127.0.0.1:8001
- The repository's git hooks switched on for every worktree

Invariants:
- Dependencies are installed before any service starts, and the launchers are told to skip their own install, which would race this one
- The Pi engine starts before genai-host, and a unit that fails to start ends the run
- Cleanup stops only processes in this run's own cgroup: factory runners and the engine's unit live in others and survive

Facts:
- genai-host is started again 5 s after a failure, or at once on status 75, with which it asks for a restart after a landing
- Leftovers of a killed run are cleared from ports 2999, 8001 and 8011 before starting
- GIGACHAD_GENAI_HOST=0 and GIGACHAD_FACTORY=0 leave out genai-host and the preview gate
- Bash does not pass a termination signal on, so the process tree is recorded before the launchers are stopped; otherwise the Next server keeps port 2999

## Directory

- [`.`](../module-map.md)
