# `factory/gates.sh`

The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
Entry: Checks and tests, run by hand and by the factory

Developers, the agent factory (which runs coding agents and merges their work) and pre-deploy checks all use this script, so they judge a change the same way. It decides which steps a change needs, runs them in parallel in a clean environment and prints a short verdict with the commands that repeat only what failed. The factory hands that output to the coding agent.

Consumes:
- A .venv here or in the main checkout, and node_modules at the root and in src/frontend
- The import graph of packages/memory-store/ts/repo_map, to find the tests a change affects
- A development or production PostgreSQL with its password in ~/.secrets, for a throwaway test database; POSTGRES_TEST_DATABASE_URL replaces it
- The factory's test slots and job limits, when the `factory` command offers them
- The network, mise and the WebKitGTK headers, for the desktop build only

Provides:
- Exit 0 for passed, 1 for a failed step, 75 for a broken environment, which the factory does not hand to the coder
- `rerun:` lines at the end of a failed run, short enough for the last 1000 characters the factory keeps
- Full logs of the last 20 runs under check-logs in the shared git directory

Invariants:
- Steps see only the few variables passed through `env -i`; one a step needs must be added to that list
- A path no rule knows runs every step but desktop, and an unjudgeable import graph runs the reached steps in full
- A step whose tests start reading files outside its paths needs a line in `set_reached_steps`, else --changed and --reuse skip it wrongly
- A pass of a narrowed run never counts for the whole step under --reuse
- The main checkout's packages are never installed or changed here, only a worktree's own
- Prints no `gate-reruns:` trailer: with one the factory would no longer repeat a failed run

State:
- Hashes of passed steps in check-passed in the shared git directory, kept seven days and used by --reuse
- The hash of the installed lockfile inside a worktree's node_modules
- A Cargo target directory in the shared git directory, used by every worktree

Facts:
- --affected is what blocks a merge; it leaves out lint. With FACTORY_OWN_TESTS=1 only the test files the change holds run
- Without a merge base, --changed and --affected run every step including desktop and lint, although the header comment excludes desktop
- Desktop starts after all other steps, because its build rewrites files the types step reads
- The packages step runs its packages one after the other, each with its types before its tests, and agent-factory beside them, its output last
- Every bun suite, genai-host's included, runs through one function on several workers; a test that exits the process ends the whole run only when there is a single worker
- A run killed before its exit trap leaves its test databases on the PostgreSQL server; nothing removes them later
- Failed pytest tests and failed bun test files run once more, alone; a pass then passes the step and prints a `flaky:` line
- Without PostgreSQL the database tests skip and the step still passes, with a note in its log
- Lint checks Python files against the merge base with origin/master only, since older code predates ruff's rules
- Python files under packages/ are never linted: they are parser fixtures, some invalid on purpose
- agent-factory's end-to-end scenarios run here only when named; the full, --changed and --affected runs leave them out
- Named tests print the last 200 lines of each step, not the full output the header comment promises
- The step list in the header comment omits `packages`, which is a step and runs by default

## Directory

- [`factory/`](../factory.md)
