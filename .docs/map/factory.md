# `factory`

Scripts that check a change to this repository and start a preview of it, for developers and the agent factory.

The agent factory has coding agents build changes in the background; it needs to know how this repository is tested and how its app is started for review. Developers use the same check script, so everyone judges a change the same way.

The check script runs its steps in a clean environment: with `--changed` or `--affected` the ones a change needs, otherwise the named ones or every step but the desktop build. Before a run with tests starts its steps, it books processor cores for all of them where the factory shares the machine's cores out. During a task the factory hands a failed step back to the coding agent with the command that repeats it, while a failed full run of a finished wave, a group of tasks that land together, blocks the wave; a broken environment has an exit code of its own and does not go to the agent. A test suite that runs in full, except the diagram service's, also leaves the time of every test beside its log, and a helper prints the slowest first. Before a wave with user-visible changes is merged, the factory calls the preview script: it brings up the app from that branch on a throwaway database for the reviewer and later takes it down again. That preview, and on request any other, is fed with a copy of the owner's present plans and with made-up findings for the Findings panel, written into the preview's own memory store; inside a preview fed with plans `preview_factory.py` takes the place of the factory's command, so that the live factory can be read there but not changed.

## Where to change

- Add a check step, or change which files cause a step to run: `factory/gates.sh`
- Let an environment variable through to the tests: `factory/gates.sh`
- Change the order of the check steps or how many cores a run books: `factory/gates.sh`
- Change what the report of test times shows: `factory/suite_times.py`
- Change the sample findings a preview shows: `factory/preview_findings.ts`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`gates.sh`](factory/gates.sh.md)                       | The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory. |
| [`import_packages.py`](factory/import_packages.py.md)   | The import-linter contract type `packages`: checks src/lib against the list of its packages in pyproject.toml. |
| [`preview.sh`](factory/preview.sh.md)                   | Starts and stops the app copy the factory's final review checks, and feeds previews with plans and sample findings. |
| [`preview_factory.py`](factory/preview_factory.py.md)   | The `factory` command inside a preview that shows the owner's real plans: it reads the real factory and changes only… |
| [`preview_findings.ts`](factory/preview_findings.ts.md) | Write sample findings into the memory store of a running preview or claimed app, so that the Findings panel is judged… |
| [`suite_times.py`](factory/suite_times.py.md)           | Measures how long each test suite of a check run takes and prints a report of the slowest tests and files. |

## Entry points

- [`factory/gates.sh`](factory/gates.sh.md) — Checks and tests, run by hand and by the factory
- [`factory/preview.sh`](factory/preview.sh.md) — Review preview of a wave, called by the factory

## Imports from

- [`packages/memory-store/ts/exploration/`](packages/memory-store/ts/exploration.md)
