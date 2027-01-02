# `factory/gates.sh`

The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory.

Developers, the agent factory (which runs coding agents and merges their work) and pre-deploy checks all use this script, so they judge a change the same way. It decides which steps and tests a change needs, books processor cores where the factory shares them out, runs the steps in a clean environment and prints a short verdict with the commands that repeat only what failed. An agent that debugs names one test or case instead: it then runs once, and a repeated call is answered with the stored failure until a file changes.

Consumes:
- A .venv here or in the main checkout, and node_modules at the root and in src/frontend
- The import graph of packages/memory-store/ts/repo_map (`affected-tests`), to find the tests a change affects and the suites whose bun or vitest configuration loads a changed file
- Docker with the postgres image compose.yaml names, for a PostgreSQL container per run; POSTGRES_TEST_DATABASE_URL replaces it
- `factory slot`, when the `factory` command has it: it runs the booked part and hands it FACTORY_TEST_JOBS and FACTORY_SLOT_HELD
- FACTORY_OWN_TESTS and FACTORY_CHANGED (the file listing a wave task's changed paths), which the factory sets to narrow what blocks that task's merge
- factory/suite_times.py, which records a full suite's times and prints the --times report
- factory/test_progress.py and FACTORY_PROGRESS, the file the factory wants the count of finished test files in
- The caller's machine file, read through scripts/machine-settings.sh for the core count; not read when FACTORY_TEST_JOBS is set
- ty and import-linter configured in pyproject.toml, ty-baseline.json, and factory/import_packages.py
- FACTORY_TEST_REPORT and the caller's PI_SESSION_ID
- A `types` script and the `workspace:` dependencies in each package's package.json

Provides:
- Exit 0 passed or no step reaches the change, 1 a step failed, 2 refused arguments, 75 broken environment (last line: the reason), which the factory does not hand to the coder
- At most one booking of cores per run, taken before its first step
- `--with-changed-desktop`: in one run every step but desktop in full, then the desktop build when `--changed desktop` would select it
- `rerun:` lines and, when every failure was settled, the `gate-reruns:` trailer as the very last line, read by packages/agent-factory/src/task/gates.ts
- `skipped:` lines below a passed or failed step
- Full logs of the last 20 runs and of the last 20 runs with test times, under check-logs in the shared git directory
- A run's temp folder, processes and container are removed when it ends, also when killed
- One line `passed|failed<TAB>NAME` per named test in the report file, unless a test got to no result or the environment is broken

Invariants:
- Steps see only the variables passed through `env -i`; one a step needs must be added to that list
- The owner process runs in a session of its own and without TMPDIR, else a kill of the run or another run's clean-up takes it
- A step whose tests start reading files outside its paths needs a line in `set_reached_steps`, else --changed and --reuse skip it wrongly; a frontend test that reads a file outside `src/frontend` without importing it also needs it in the pattern that sets `frontend_all`, else `vitest --changed` skips the test
- A quick test of a rule over many files, or one that reads files it does not import, needs those paths in `add_repository_wide_checks`, else a wave's task that breaks it merges and it fails only at the wave's own checks
- A file outside a TypeScript project's folder that the project compiles against must be in the pattern that adds that project to `type_projects`, else --changed skips its type check
- A new global that the selection sets and a step reads must be added to the `declare -p` list in `run_booked_steps`
- A new way for a test step to fail without a rerun must call `note_failure_not_rerun`, and a named test that ends without a result `note_broke_off`
- Output a step's runner is still collecting must lie in the step's log or a `tmp.*` file directly in TMPDIR, else the watch for silent steps does not see it grow
- A line import-linter prints for a problem must match the types pattern of `summary`
- The end-to-end scenarios of agent-factory are excluded in four places, which must agree

State:
- A temp folder gates.<random> per run
- check-passed (for --reuse) and check-failed (stored failures of named tests), both kept 8 days (`find -mtime +7`), and check-logs, all in the shared git directory
- The installed lockfile's hash inside a worktree's node_modules
- A Cargo target directory desktop-target in the shared git directory

Facts:
- Steps run with NO_COLOR=1 because the script parses their tools' output, which coloring for the caller's TERM would otherwise change
- In a large run (the python, frontend or agent-factory suite running more than half its test files, a step --reuse skips not counted) python and packages start after the frontend and the suites share the booked workers; the desktop build always comes last, as it rewrites next-env.d.ts and .next/types
- In a large run python and agent-factory, when both run, each get three fifths of the workers, and at least 2 when the run has 2 or more
- A full disk is 75: a failed step counts when its log holds the system's no-space error at a line's end (lines of failed or skipped test titles left out) or TMPDIR or the shared git directory takes no new file; so does a run that does not pass and ends while it can write no file
- A failing test whose output ends a line with the system's no-space error is reported as a broken environment, so tests of the gate keep it out of their own output
- With --with-changed-desktop the change only decides about desktop: the other steps and their --reuse keys are those of a full run
- With --with-changed-desktop the build starts only when every other step passed, a reused pass included; else the run prints that desktop was not built and records no pass of it
- --with-changed-desktop with a step or test name, --changed or --affected is refused with exit 2
- Steps still running after 1800 s end the run with 75, keeping the logs; the desktop build of --with-changed-desktop gets a limit of its own, counted from its start
- Steps that together print nothing for 600 s, plus the --timeout limit when given, end the run with 75; this watch stops before the desktop build, which is silent for minutes
- Outside a named run, failed pytest tests and failed vitest and bun test files run once more alone; a pass then passes the step with a `flaky:` line
- Outside a named run, memory-store's bun tests run on at most three workers with --no-isolate
- Bun suites get 60 s per test here instead of bun's 5 s; a preload's setDefaultTimeout or a test's own limit wins over that, and --timeout overrides the preload's but not a test's own limit
- Without Docker or the postgres image the database tests skip and the step passes with `skipped:` lines; a container that does not come up is 75
- Without a merge base, --changed and --affected narrow nothing: the named steps run in full, or all of them, desktop included (--with-changed-desktop adds desktop too)
- Lint checks Python files changed against origin/master, and only against HEAD when there is no such merge base
- With a merge base, --affected leaves out lint
- With FACTORY_OWN_TESTS=1 --affected runs only the changed test files, plus the generated-file comparisons, tests/test_package_manifests.py and the quick repository-wide tests the changed paths call for; when that is nothing it prints so and exits 0
- The repository-wide tests added that way are chosen in `add_repository_wide_checks` and none is added for a changed path holding `.test.`
- With --changed or --affected, a suite of a package, genai-host or the frontend whose bun or vitest configuration loads a changed file before its tests runs in full; changed .py and .md files are not asked about
- When the import graph cannot tell those test setups, every suite of packages/, genai-host and the frontend runs in full
- A suite selected this way never adds a step the caller's named steps leave out
- With --affected, a file that a bunfig.toml preload line names is not counted as a user of the changed files, since it would select every test of its package
- Without FACTORY_TEST_JOBS a suite runs on every core but one, at most 10
- The main checkout's packages are never installed here; src/c4/node_modules left by npm is deleted in any checkout
- A .ts file below agents/ or agents/package.json (the agents' hand-over contracts) reaches types, genai-host, packages and openapi; with --changed its packages are agent-factory and those that depend on agent-definitions
- Any other change below agents/ reaches packages and openapi (--affected adds types)
- The packages step type-checks a package it reaches itself when the run's types step does not check it
- The `openapi` step compares the generated API types with the backend's schema and, through scripts/sync-factory-answers.sh --check, the frontend's copies of the factory's answers and its answer-check tables
- A change of src/frontend/lib/domain/brainstorm.ts, factory.ts or factoryAnswers.ts reaches openapi too, as the frontend's answer-check tables are generated from their types
- A change below genai-host/ or pi-extensions/ reaches types and genai-host; a .ts file below genai-host/src also openapi; genai-host/test/noteLinkCases.json also the frontend, whose test imports it, and genai-host/src/tools/chatTools.ts also python, whose test reads it
- A change of a src/frontend/lib/__tests__/*Cases.json file or of features/chat/__tests__/attachedFilesCases.json, cases the frontend's and the Python tests share, reaches python besides lint, types and frontend
- A change of src/frontend/components/content/HtmlFrame.tsx also reaches python, whose test compares its content policy with the widget page's
- A change of src/c4/layout.ts also reaches the frontend, whose test compares its frame sizes with the diagram service's
- A change of src/frontend/lib/repo-map/, lib/wheelGestures.ts or lib/twoFingerGesture.ts also reaches packages (memory-store), whose map explorer imports them
- A change of packages/harness-bridge/src/handedOnEnvironment.json also reaches python, as the backend's `!` commands read that allow-list
- With --changed, a change of src/c4/wire.ts or layout.ts, of a repo_map types.ts or below packages/harness-bridge type-checks the frontend project too, which compiles against them
- With --changed, a change under genai-host, pi-extensions or packages, or of a .ts or .json file below perf/ or agents/, type-checks both the genai-host and the pi-extensions projects
- --affected does not narrow the TypeScript projects and packages that types checks, unless the change reaches no step beside ty's baseline
- The map explorer's page/zoom.ts and visualize/styles.css also reach the frontend, whose tests compare them with the web app's: a change of styles.css runs every frontend test with --changed, and one of zoom.ts type-checks the frontend

## Directory

- [`factory/`](../factory.md)
