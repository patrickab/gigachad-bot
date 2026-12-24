# `factory/gates.sh`

The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
Entry: Checks and tests, run by hand and by the factory

Developers, the agent factory (which runs coding agents and merges their work) and pre-deploy checks all use this script, so they judge a change the same way. It decides which steps a change needs, runs them in parallel in a clean environment and prints a short verdict with the commands that repeat only what failed. The factory hands that output to the coding agent. Full runs also keep the time of every test.

Consumes:
- A .venv here or in the main checkout, and node_modules at the root, in src/frontend and in src/c4; missing ones of src/c4 are copied from the main checkout
- The import graph of packages/memory-store/ts/repo_map, to find the tests a change affects
- Docker with the postgres image compose.yaml names, for a PostgreSQL container per run; POSTGRES_TEST_DATABASE_URL replaces it
- The factory's test slots and job limits, when the `factory` command offers them
- factory/suite_times.py, which wraps the test command of a suite that runs in full and prints the --times report
- The network, mise and the WebKitGTK headers, for the desktop build only
- The caller's machine file, read through scripts/machine-settings.sh for the core count; not read when FACTORY_TEST_JOBS is set

Provides:
- Exit 0 for passed, 1 for a failed step, 75 for a broken environment, which the factory does not hand to the coder
- `rerun:` lines at the end of a failed run
- Full logs of the last 20 runs, and of the last 20 runs with test times, under check-logs in the shared git directory
- The time of every test of a suite that ran in full, beside its log, and a report of them with --times
- A run's temp folder, processes and container are gone when it ends, and within seconds after it is killed
- `skipped:` lines below a passed or failed step: how many tests did not run, their names, and the reason where the runner tells it (pytest, node)

Invariants:
- Steps see only the few variables passed through `env -i`; one a step needs must be added to that list
- The owner process runs in a session of its own and without TMPDIR, else a kill of the run or another run's clean-up takes it
- Only the owner starts the container: a `docker run` killed with the run could create one after the clean-up
- A path no rule knows runs every step but desktop, and an unjudgeable import graph runs the reached steps in full
- A step whose tests start reading files outside its paths needs a line in `set_reached_steps`, else --changed and --reuse skip it wrongly
- A pass of a narrowed run never counts for the whole step under --reuse, and a narrowed suite records no test times
- The time measurement sits inside `factory slot`, so waiting for a slot is not counted
- The main checkout's packages are never installed or changed here, only a worktree's own
- Steps get a GIGACHAD_MACHINE_FILE that does not exist; `factory slot` itself gets the caller's, since it books cores by it, and hides it again from its command

State:
- A temp folder gates.<random> per run, the TMPDIR of its steps, which also carries the requests to the owner process
- Records of passed steps in check-passed in the shared git directory, named by a hash and holding the skipped lines of that run, kept seven days and used by --reuse
- The hash of the installed lockfile inside a worktree's node_modules
- A Cargo target directory in the shared git directory, used by every worktree

Facts:
- Every process whose TMPDIR is the run's folder is killed when the run ends: a daemon that must outlive it needs another TMPDIR
- The clean environment drops PI_CODING_AGENT_DIR and XDG_RUNTIME_DIR: a `factory slot` started from here uses the factory home below ~/.pi/agent, and agent-factory's tests that need a systemd user manager skip
- Bun suites get a limit of 60 s per test here instead of bun's 5 s; a setDefaultTimeout in a preload or test file and a test's own limit win over it, so agent-factory keeps the limit of its preload
- A plain `bun test` in a package has bun's 5 s limit and can fail on a loaded machine where this script passes
- A suite runs on every core of the machine but one, at most 10, unless FACTORY_TEST_JOBS says otherwise
- The packages suite records times only when every package runs in full
- --affected is what blocks a merge; it leaves out lint. With FACTORY_OWN_TESTS=1 only the test files the change holds run
- Without a merge base, --changed and --affected run every step including desktop and lint, although the header comment excludes desktop
- Desktop starts after all other steps
- The packages step runs agent-factory beside the other packages, which run one after the other
- Failed pytest tests and failed bun test files run once more, alone; a pass then passes the step and prints a `flaky:` line
- Without Docker or the postgres image the database tests skip and the step still passes, with `skipped:` lines below it; a container that does not come up is 75
- Lint checks Python files against the merge base with origin/master only, since older code predates ruff's rules
- Python files under packages/ are never linted: they are parser fixtures, some invalid on purpose
- agent-factory's end-to-end scenarios run here only when named; the full, --changed and --affected runs leave them out
- Named tests print the last 200 lines of each step, not the full output the header comment promises
- The step list in the header comment omits `packages`, which is a step and runs by default
- A refused machine file ends every run that selected a step with 75, also one without tests such as lint, unless FACTORY_TEST_JOBS is set
- The c4 step is 75 without the C4 packages, while the python step runs on and its two architecture tests skip
- The c4 step records no test times: factory/suite_times.py does not know the suite
- Skipped pytest and vitest tests are read from the JUnit report, because the runners' own output does not name them
- A dry run's output must not hold the word "skipped" for a step that would run: tests/test_gates_selection.py takes it for a reused pass

## Directory

- [`factory/`](../factory.md)
