# `factory`

Scripts that check a change to this repository and start a preview of it, for developers and the agent factory.

The agent factory has coding agents build changes in the background; it needs to know how this repository is tested and how its app is started for review. Developers use the same check script, so everyone judges a change the same way.

The check script runs its steps in a clean environment: with `--changed` or `--affected` the ones a change needs, otherwise the named ones or every step but the desktop build, which `--with-changed-desktop` adds after the others passed when the change needs it. With `--changed` or `--affected`, a test suite whose bun or vitest configuration loads a changed file before its tests runs in full. Before a run with tests starts its steps, it books processor cores for all of them where the factory shares the machine's cores out. During a task the factory hands a failed step back to the coding agent with the command that repeats it, while a failed full run of a finished wave, a group of tasks that land together, blocks the wave; a broken environment has an exit code of its own and does not go to the agent. Around a check run the factory can name a file in which the script keeps how many of the selected test files are done, except in a run of named tests (`test_progress.py`). A test suite that runs in full, except the diagram service's, also leaves the time of every test beside its log (a package's suite only in a run that covers every package), and a helper prints the slowest first. Before a wave with user-visible changes is merged, the factory calls the preview script: it brings up the app from that branch on a throwaway database for the reviewer and later takes it down again. That preview, and on request any other, is fed with a copy of the owner's present plans and with made-up findings for the Findings panel, written into the preview's own memory store; inside a preview fed with plans `preview_factory.py` takes the place of the factory's command: it runs the factory code of the checkout that fed the preview, which reads the owner's factory data and changes only the copy. The app an agent claims to try its change has a script of its own, `preview_seed.py`: as a claim step of `factory.yaml` it fills the empty database and data folder before the app starts, so that a repository, documents and agent threads are there to open, and it writes a direct link to each. The files it copies into that repository lie in `preview_samples/`. For such an app `preview_sample_plan.py` makes up a factory plan of that repository without the owner's data; `preview_factory.py` then reads the sample instead, and feeding the owner's plans replaces it.

## Where to change

- Add a check step, or change which files cause a step to run: `factory/gates.sh`
- Let an environment variable through to the tests: `factory/gates.sh`
- Change the order of the check steps or how many cores a run books: `factory/gates.sh`
- Change what the report of test times shows: `factory/suite_times.py`
- Change the sample findings a preview shows: `factory/preview_findings.ts`
- Change what a claimed app holds when an agent opens it: `factory/preview_samples`, `factory/preview_seed.py`
- Change the waves, tasks or ideas of the made-up plan: `factory/preview_sample_plan.ts`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`preview_samples/`](factory/preview_samples.md)              | Made-up sample files that a claimed app holds, so that agents can check how the app shows each kind of file. |
| [`gates.sh`](factory/gates.sh.md)                             | The repository's one check pipeline: lint, types, tests and build checks, for developers and the agent factory. |
| [`import_packages.py`](factory/import_packages.py.md)         | Custom import rule that checks the Python library's packages only import what their declared list allows. |
| [`preview.sh`](factory/preview.sh.md)                         | Starts and stops the app copy the factory's final review checks, and feeds previews with plans and sample findings. |
| [`preview_factory.py`](factory/preview_factory.py.md)         | Stand-in for the factory command inside a preview, so that it can change only the data fed into that preview. |
| [`preview_findings.ts`](factory/preview_findings.ts.md)       | Writes made-up findings into a running preview so that its findings overview can be judged on realistic entries. |
| [`preview_sample_plan.py`](factory/preview_sample_plan.py.md) | Gives a claimed app a made-up factory plan of its sample repository, so that its factory views have content. |
| [`preview_sample_plan.ts`](factory/preview_sample_plan.ts.md) | Writes the records of a sample plan with a merged, a running and a blocked wave, for a claimed app to show. |
| [`preview_seed.py`](factory/preview_seed.py.md)               | Fills a claimed app with sample content before it starts, so that a UI check finds one example of each kind. |
| [`suite_times.py`](factory/suite_times.py.md)                 | Measures how long each test suite of a check run takes and prints a report of the slowest tests and files. |

## Entry points

- [`factory/gates.sh`](factory/gates.sh.md) — Checks and tests, run by hand and by the factory
- [`factory/preview.sh`](factory/preview.sh.md) — Review preview of a wave, called by the factory
- [`factory/preview_findings.ts`](factory/preview_findings.ts.md) — factory/preview.sh findings <preview url>
- [`factory/preview_seed.py`](factory/preview_seed.py.md) — on_claim step of factory.yaml for a claimed app

## Imports from

- [`packages/agent-factory/src/`](packages/agent-factory/src.md)
- [`packages/agent-factory/src/base/`](packages/agent-factory/src/base.md)
- [`packages/agent-factory/src/plan/`](packages/agent-factory/src/plan.md)
- [`packages/agent-factory/src/task/`](packages/agent-factory/src/task.md)
- [`packages/agent-factory/src/wave/`](packages/agent-factory/src/wave.md)
- [`packages/memory-store/ts/exploration/`](packages/memory-store/ts/exploration.md)
- [`src/`](src.md)
- [`src/lib/content/`](src/lib/content.md)
- [`src/lib/foundation/`](src/lib/foundation.md)
- [`src/lib/host_files/`](src/lib/host_files.md)
- [`src/lib/previews/`](src/lib/previews.md)
- [`src/lib/storage/`](src/lib/storage.md)
- [`src/lib/threads/`](src/lib/threads.md)
