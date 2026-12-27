# `factory/gates.sh`

The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
Entry: Checks and tests, run by hand and by the factory

Developers, the agent factory (which runs coding agents and merges their work) and pre-deploy checks all use this script, so they judge a change the same way. It decides which steps and tests a change needs, books processor cores where the factory shares them out, runs the steps in a clean environment and prints a short verdict with the commands that repeat only what failed. An agent that debugs names one test or case instead: it then runs once, and a repeated call is answered with the stored failure until a file changes.

Consumes:
- A .venv here or in the main checkout, and node_modules at the root and in src/frontend
- The import graph of packages/memory-store/ts/repo_map (`affected-tests`), to find the tests a change affects
- Docker with the postgres image compose.yaml names, for a PostgreSQL container per run; POSTGRES_TEST_DATABASE_URL replaces it
- `factory slot`, when the `factory` command has it: it runs the booked part and hands it FACTORY_TEST_JOBS and FACTORY_SLOT_HELD
- factory/suite_times.py, which records a full suite's times and prints the --times report
- factory/test_progress.py and FACTORY_PROGRESS, the file the factory wants the count of finished test files in
- The caller's machine file, read through scripts/machine-settings.sh for the core count; not read when FACTORY_TEST_JOBS is set
- ty and import-linter configured in pyproject.toml, ty-baseline.json, and factory/import_packages.py
- FACTORY_TEST_REPORT and the caller's PI_SESSION_ID
- A `types` script and the `workspace:` dependencies in each package's package.json

Provides:
- Exit 0 passed, 1 a step failed, 75 broken environment (last line: the reason), which the factory does not hand to the coder
- At most one booking of cores per run, taken before its first step
- `rerun:` lines and, when every failure was settled, the `gate-reruns:` trailer as the very last line, read by packages/agent-factory/src/task/gates.ts
- `skipped:` lines below a passed or failed step
- Full logs of the last 20 runs and of the last 20 runs with test times, under check-logs in the shared git directory
- A run's temp folder, processes and container are removed when it ends, also when killed
- One line `passed|failed<TAB>NAME` per named test in the report file, unless a test got to no result or the environment is broken

Invariants:
- Steps see only the variables passed through `env -i`; one a step needs must be added to that list
- The owner process runs in a session of its own and without TMPDIR, else a kill of the run or another run's clean-up takes it
- A step whose tests start reading files outside its paths needs a line in `set_reached_steps`, else --changed and --reuse skip it wrongly
- A new global that the selection sets and a step reads must be added to the `declare -p` list in `run_booked_steps`
- A new way for a test step to fail without a rerun must call `note_failure_not_rerun`, and a named test that ends without a result `note_broke_off`
- A line import-linter prints for a problem must match the types pattern of `summary`
- The end-to-end scenarios of agent-factory are excluded in four places, which must agree

State:
- A temp folder gates.<random> per run
- check-passed (7 days, for --reuse), check-failed (stored failures of named tests, 7 days) and check-logs in the shared git directory
- The installed lockfile's hash inside a worktree's node_modules
- A Cargo target directory desktop-target in the shared git directory

Facts:
- In a large run (a suite running more than half its test files) python and packages start after the frontend and the suites share the booked workers; the desktop build always comes last, as it rewrites next-env.d.ts and .next/types
- Steps still running after 1800 s end the run with 75, keeping the logs
- Outside a named run, failed pytest tests and failed vitest and bun test files run once more alone; a pass then passes the step with a `flaky:` line
- memory-store's bun tests run on at most three workers with --no-isolate
- Bun suites get 60 s per test here instead of bun's 5 s; a setDefaultTimeout or a test's own limit wins, unless --timeout is given
- Without Docker or the postgres image the database tests skip and the step passes with `skipped:` lines; a container that does not come up is 75
- Without a merge base, --changed and --affected run every step including desktop, although the header comment excludes desktop
- Lint checks Python files changed against origin/master, and only against HEAD when there is no such merge base
- --affected leaves out lint; with FACTORY_OWN_TESTS=1 only the changed test files run, plus the generated-file comparisons and tests/test_package_manifests.py the changed paths call for
- Without FACTORY_TEST_JOBS a suite runs on every core but one, at most 10
- The main checkout's packages are never installed here; src/c4/node_modules left by npm is deleted in any checkout
- A change below agents/ reaches the packages step (as packages/agent-factory) and openapi

## Directory

- [`factory/`](../factory.md)
