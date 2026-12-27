# `factory/gates.sh`

The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.
Entry: Checks and tests, run by hand and by the factory

Developers, the agent factory (which runs coding agents and merges their work) and pre-deploy checks all use this script, so they judge a change the same way. It decides which steps a change needs, books processor cores for the whole run where the factory shares them out, runs the steps in a clean environment and prints a short verdict with the commands that repeat only what failed. The factory hands that output to the coding agent. Full runs also keep the time of every test. An agent that debugs names one test or case instead: it then runs once, and a repeated call is answered with the stored failure until a file changes.

Consumes:
- A .venv here or in the main checkout, and node_modules at the root and in src/frontend
- The import graph of packages/memory-store/ts/repo_map, to find the tests a change affects
- Docker with the postgres image compose.yaml names, for a PostgreSQL container per run; POSTGRES_TEST_DATABASE_URL replaces it
- `factory slot`, when the `factory` command has it: it runs the booked part and hands it FACTORY_TEST_JOBS and FACTORY_SLOT_HELD
- factory/suite_times.py, which wraps the test command of a suite that runs in full and prints the --times report
- mise and the WebKitGTK headers, for the desktop build only
- The caller's machine file, read through scripts/machine-settings.sh for the core count; not read when FACTORY_TEST_JOBS is set
- A `types` script in the package.json of each package
- The `name` and `workspace:` dependencies in each package's package.json, to find the packages that depend on a changed one
- ty and import-linter in the .venv, configured in pyproject.toml, and ty-baseline.json, the known Python type errors; factory/import_packages.py, the rule type a list of packages there uses
- FACTORY_TEST_REPORT, the path `factory slot` gives the command it books, and the caller's PI_SESSION_ID, which only this script's own `factory slot` gets to see

Provides:
- Exit 0 for passed, 1 for a failed step, 75 for a broken environment, which the factory does not hand to the coder
- At most one booking of cores per run, taken before its first step, and exactly the booked number of workers for each test runner
- `rerun:` lines at the end of a failed run, above the trailer when there is one
- Full logs of the last 20 runs, and of the last 20 runs with test times, under check-logs in the shared git directory
- The time of every test of a suite that ran in full, beside its log, and a report of them with --times
- A run's temp folder, processes and container are gone when it ends, and within seconds after it is killed
- `skipped:` lines below a passed or failed step: how many tests did not run, their names, and the reason where the runner tells it (pytest, node)
- The trailer `gate-reruns: {"flaky": [...], "reran": [...]}` as the very last line of a run that settled all its failures itself, also when it passed with flaky tests; the factory then does not repeat the run
- Named tests (files or cases as arguments, without --changed, --affected and FACTORY_OWN_TESTS) run once each; a step or package script named beside them keeps its repeats
- The same call of only named tests in the same worktree answers with its stored failure and exit 1, without a booking, until a file git does not ignore changes or --again is given
- One line `passed|failed<TAB>NAME` per named test in the report file, also for a test named twice, unless a test got to no result or the environment is broken
- --timeout SECONDS limits each named bun, vitest or pytest test; refused with src/c4 tests and without a named test
- A package or workspace link of the lockfile that is missing from node_modules never fails a check: a worktree installs its own packages, and what stays missing, or is missing in the main checkout, is 75 with the package and the repair command

Invariants:
- Steps see only the few variables passed through `env -i`; one a step needs must be added to that list
- The owner process runs in a session of its own and without TMPDIR, else a kill of the run or another run's clean-up takes it
- Only the owner starts the container: a `docker run` killed with the run could create one after the clean-up
- A path no rule knows runs every step but desktop, and an unjudgeable import graph runs the reached steps in full
- A step whose tests start reading files outside its paths needs a line in `set_reached_steps`, else --changed and --reuse skip it wrongly
- A pass of a narrowed run never counts for the whole step under --reuse, and a narrowed suite records no test times
- The packages step leaves a package's types to the types step when the run has one that covers the package; its --reuse key says so, so that pass does not count for a run without the types step
- A new global that a step reads and the selection sets must be added to the `declare -p` list in `run_booked_steps`, else the booked part does not see it
- The booked command starts with `bash factory/gates.sh`: the core budget sizes a probe by these two words
- The booked part must not signal the run's end (`end_run`): the outer run still reports from the temp folder
- The main checkout's packages are never installed here, a fault in them is only reported with the repair command; the one thing removed from them is npm's leftover src/c4/node_modules
- Steps get a GIGACHAD_MACHINE_FILE that does not exist; `factory slot` and the booked part it starts get the caller's, and the booked part hides it again
- In the types step ty runs first, then the import rules, then the TypeScript checks: a summary keeps its first 50 lines, and of the Python checks only ty's errors have a limit of their own there
- A failure that was not run again here leaves the trailer out, except of lint, types and openapi: with a trailer the factory skips the second whole run that rescues flaky failures. A new way for a test step to fail without a rerun must call `note_failure_not_rerun`
- FACTORY_TEST_REPORT and PI_SESSION_ID are unset before any step starts: no test may see them
- A named test that ends without a result must call `note_broke_off`, else its failure is stored and reported as one of the test
- A stored failure is removed before its tests run again, so a later pass with --again is not answered with the old failure
- A line import-linter prints for a problem must match the types pattern of `summary`, else it can be missing from the output: factory/import_packages.py starts each of its problems with `- `
- Python tests lie in tests/ and src/lib/NAME/tests/: each pattern for test files here must match both, else a package's tests are left out without an error

State:
- A temp folder gates.<random> per run, the TMPDIR of its steps, which also carries the requests to the owner process and, in a booked run, the selection and the steps' exit codes
- Records of passed steps in check-passed in the shared git directory, named by a hash and holding the skipped lines of that run, kept seven days and used by --reuse
- The hash of the installed lockfile inside a worktree's node_modules, written only after an install that left no package missing
- A Cargo target directory in the shared git directory, used by every worktree
- Stored failures of named tests in check-failed in the shared git directory, named by a hash of worktree, tests, limit and files, kept seven days

Facts:
- --changed checks the types of the packages whose own files changed and of those that depend on them through `workspace:` entries, directly or through others, but runs the tests of the changed packages only; --affected and a full run check the types of every package
- A change below agents/ (the agent definitions) reaches the packages step, where it counts as a change of packages/agent-factory, and the openapi step: the frontend's copy of the factory's actions holds the definitions' descriptions
- A booked part that ends without its exit codes file makes the run 75, also when `factory slot` answers 0
- `factory slot` runs in the background under `wait`, so that a signal to the run ends it at once instead of after the steps
- The booking is a `suite` when the run executes more than half of the test files of the Python tests, the frontend or packages/agent-factory, else a `probe`; lint, types, openapi and a dry run book nothing
- All steps but desktop run in parallel, and agent-factory's suite beside the other packages, although each runner starts as many workers as cores are booked: measured on 8 booked cores, the test steps one after another took about 20 percent longer. `run_steps` alone holds the order of the steps
- Named Python tests of a single file run without xdist, whose loadfile distribution could not spread them
- Every process whose TMPDIR is the run's folder is killed when the run ends: a daemon that must outlive it needs another TMPDIR
- The clean environment drops PI_CODING_AGENT_DIR and XDG_RUNTIME_DIR: a `factory slot` started from here uses the factory home below ~/.pi/agent, and agent-factory's tests that need a systemd user manager skip
- The clean environment also drops PYTEST_ADDOPTS: pytest options for a run inside a test repository have to come from that repository's own config, else every installed pytest plugin loads
- Bun suites get a limit of 60 s per test here instead of bun's 5 s; a setDefaultTimeout in a preload or test file and a test's own limit win over it, so agent-factory keeps the limit of its preload, unless --timeout is given: that adds a preload which runs after those of bunfig.toml
- A plain `bun test` in a package has bun's 5 s limit and can fail on a loaded machine where this script passes
- Without FACTORY_TEST_JOBS a suite runs on every core of the machine but one, at most 10
- The packages suite records times only when every package runs in full
- --affected is what blocks a merge; it leaves out lint. With FACTORY_OWN_TESTS=1 only the test files the change holds run, and for the paths that can break them the comparisons of the API types and of the factory's answer copies (parts of openapi) and tests/test_package_manifests.py
- Without a merge base, --changed and --affected run every step including desktop and lint, although the header comment excludes desktop
- Except in a named run, failed pytest tests and failed vitest and bun test files run once more, alone; a pass then passes the step and prints a `flaky:` line with their names
- Without Docker or the postgres image the database tests skip and the step still passes, with `skipped:` lines below it; a container that does not come up is 75
- Lint checks Python files against the merge base with origin/master only, since older code predates ruff's rules
- Python files under packages/ are never linted: they are parser fixtures, some invalid on purpose
- agent-factory's end-to-end scenarios run here only when named by file; the full, --changed and --affected runs and `packages/agent-factory:test` leave them out
- Named tests print the last 200 lines of each step, not the full output the header comment promises
- A refused machine file ends every run that selected a step with 75, also one without tests such as lint, unless FACTORY_TEST_JOBS is set
- Without a root node_modules the c4 step, and a types step that checks src/c4, are 75, while the python step runs on and its two architecture tests skip; with an incomplete one that no install repairs the python step is 75 too
- src/c4's packages are the root workspace's: in any checkout, main or worktree, whose src/c4 holds no package-lock.json, an npm-installed src/c4/node_modules is deleted before the root's packages are used, else it would shadow them
- The c4 step records no test times: factory/suite_times.py does not know the suite
- Skipped pytest and vitest tests are read from the JUnit report, because the runners' own output does not name them
- A dry run's output must not hold the word "skipped" for a step that would run: tests/test_gates_selection.py takes it for a reused pass
- ty reports no baseline entry whose error is gone: a leftover entry hides the error's return until ty runs with --update-baseline
- import-linter runs through the interpreter: a worktree's .venv has the main checkout's packages but not its scripts
- The import rules belong to the types step, not to lint, because --affected leaves lint out: two branches can each keep the rules and break them together
- A summary names at most 25 Python type errors, also when no TypeScript error stands beside them
- c4 and desktop failures, a test run that broke off or names no test file, and a failed package script other than `types` are never run again here
- A named bun or vitest case loads its file twice: the runners match a pattern against the joined describe titles and title, where a short title also matches longer ones, so the cases are listed first and the pattern names exactly the wanted ones
- pytest's limit is a plugin written into the run's temp folder that uses SIGALRM: it does not end a call stuck in C code
- A pytest file that does not import counts as a run that broke off: neither stored nor reported
- The full python step names no folder: `testpaths` in pyproject.toml decides that it runs, and reruns with --last-failed, the tests of tests/ and of src/lib/NAME/tests/
- ty leaves out src/lib/NAME/tests/, as it never checks tests/
- A pyproject.toml of a package in src/lib reaches lint, types, python and openapi, the root's every step but desktop
- The check of node_modules looks only at each package's package.json: a package that has it but lacks other files goes unnoticed, and `bun install --frozen-lockfile` does not repair it either
- Packages of another version than the lockfile count as a fault only in a worktree without a stamp and only when the main checkout has yet another version: run-genai-host.sh installs the Pi SDK there past the lockfile
- The copy of the main checkout's root packages into a worktree without any holds packages.lock of the shared git directory, which installs in the main checkout hold

## Directory

- [`factory/`](../factory.md)
