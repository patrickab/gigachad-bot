# `factory`

Scripts that check a change to this repository and start a preview of it, for developers and the agent factory.

The agent factory has coding agents build changes in the background; it needs to know how this repository is tested and how its app is started for review. Developers and pre-deploy checks use the same check script, so everyone judges a change the same way.

The check script works out which steps a change needs and runs them in a clean environment. A failed step goes back to the coding agent with the command that repeats it, while a broken environment has an exit code of its own and does not. A test suite that runs in full also leaves the time of every test beside its log, and a helper prints them slowest first, so that a test that becomes slow is noticed. Before a wave, a group of tasks that land together, is merged, the preview script brings up the app from that branch on a throwaway database for the reviewer and takes it down again.

## Where to change

- Add a check step, or change which files cause a step to run: `factory/gates.sh`
- Let an environment variable through to the tests: `factory/gates.sh`
- Change what the report of test times shows: `factory/suite_times.py`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`gates.sh`](factory/gates.sh.md)             | The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory. |
| [`preview.sh`](factory/preview.sh.md)         | Starts and stops the running copy of the app that the factory's final review checks for a wave of tasks. |
| [`suite_times.py`](factory/suite_times.py.md) | The test times of factory/gates.sh: measures a suite while it runs, and prints the report of `factory/gates.sh --times`. |

## Entry points

- [`factory/gates.sh`](factory/gates.sh.md) — Checks and tests, run by hand and by the factory
- [`factory/preview.sh`](factory/preview.sh.md) — Review preview of a wave, called by the factory
