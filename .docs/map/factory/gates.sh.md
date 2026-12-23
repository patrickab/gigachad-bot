# `factory/gates.sh`

The hermetic test pipeline for gigachad-bot: lint, types, python, frontend, pi-host, packages, openapi, desktop steps.

One entry for local runs, the factory's gates (factory.yaml) and checks before a redeploy. Steps run in parallel under nice; test commands go through the factory's shared test slots, so slot waiting is inside a gate's duration.

Consumes:
- factory test slots (`factory slot --`)
- deploy/lib.sh
- git merge base with the target branch for --changed, --affected and --fix
- the import graph's answer for --affected: packages/memory-store/ts/repo_map/cli.ts affected-tests
- the output of bun test, vitest and packages/agent-factory/scripts/changed-tests.ts, and pytest's lastfailed cache, to name what failed

Provides:
- `--changed` narrows steps to what the diff reaches
- `--affected` runs type checks, openapi, only the affected tests and the desktop build when the change reaches it, never lint or a package's size check
- `--fix` lets ruff and eslint repair the changed files before any step starts; what is left fails `lint`
- `--reuse` skips a step that passed on the same files and scope
- `--dry-run` prints each step's commands instead of running them
- exit 75 = broken environment (the factory blocks the task as infra)
- arguments that run one test: a test file under tests/, src/frontend/, pi-host/ or packages/, a pytest node id, or `packages/NAME:SCRIPT`
- a failed run (exit 1) ends with one `rerun: factory/gates.sh ...` line per failed step
- a passed step whose failed tests (python) or test files (packages) passed when repeated once has a `flaky:` line below its own

Invariants:
- `set_reached_steps` decides both which steps a change runs and which files are in a step's reuse key: a step that reads a file outside its paths needs a line there, or a stale pass is reused
- A pass of a run narrowed to some tests never counts for the whole step
- A path the import graph cannot judge (an untracked or deleted file among them), or a graph that cannot answer, runs the reached steps in full
- A rerun line holds only arguments the script itself accepts; a failure nothing can be named for reruns its whole step
- The `failed:` line and all rerun lines fit in the last 1000 characters of the output, all the factory hands on (ERROR_TAIL_CHARS in packages/agent-factory/src/base/util.ts)
- The packages step repeats failed files only when everything that failed is an existing test file; a `bun test` run of several files that broke off (no `Ran N tests` line) is never repeated: files that never ran would count as passed

State:
- `<git common dir>/check-passed`: passed steps for --reuse, dropped after 7 days
- `<git common dir>/check-logs`: full logs of the last 20 runs

Facts:
- The import graph misses code loaded by path or by package name; `unseen_users` searches for its users at run time, so a packages/agent-factory change runs nearly its whole suite

## Directory

- [`factory/`](../factory.md)
