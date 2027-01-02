# Agent factory

How coding work runs in the background here: a request becomes a commit that passed checks and review, without anyone
watching. Read the first three sections for the picture, the rest when you change something.
What the factory is, in one picture: [its README](../packages/agent-factory/README.md).
How plans, goals, links and waves work together, from approval to landing: [planning](../packages/agent-factory/.docs/planning.md). This runbook does not repeat it.
Implementation contracts: `.docs/architecture.md` ("Agent factory"). Source map: `.docs/module-map.md`.

## At a glance

- **A task** is one request carried out by a coder agent in its own git worktree: code, check, merge. One task
  is one commit.
- **A wave** is a set of tasks declared together. They build on one central branch, are reviewed once as a whole (a task declared with `review: true` also on its own, before it merges), and merge
  into the target branch as a whole. Waves of a plan merge into the plan's branch, which lands the same way.
- **The target's history is clean**: a plan leaves one commit per wave with a goal below a merge commit, a wave without a
  plan one commit. The factory's git still sees the original commits as merged; to merge such a target by hand, see
  [what a landing leaves](../packages/agent-factory/.docs/central-worktree.md#what-a-landing-leaves-on-a-target).
- **A central branch** collects work and lands on its target as a whole: a plan, a wave and a session's workspace each have
  one. Its checkout is a **central worktree** (a wave has none), a coder's own copy a **task worktree**. How they relate
  and differ: [central branches](../packages/agent-factory/.docs/central-worktree.md).
- **Nothing merges unchecked**: quick checks after every coder turn, a task's own tests at its merge, and before a wave lands one review of its whole change, then the whole suite on what was approved.
- **gigachad is a thin client.** The factory is a package of its own and runs with or without gigachad. gigachad adds
  the board, the settings dialog, previews and a revert on removal.
- **No CI server.** The checks a CI would run are `factory/gates.sh`, and the factory runs them before every merge
  ("Checks" below).

```mermaid
flowchart LR
  S[Supervisor<br/>a Pi session or you] -- declares --> F[agent-factory<br/>core]
  F -- starts --> C[Coders<br/>one task worktree each]
  C -- commit --> W[Central branch<br/>of the wave]
  W -- whole change --> R[Reviewer]
  R -- approved, then the full suite --> T[Target branch]
  R -- findings become a fix task --> C
  F -- notices --> S
  M[(memory-store<br/>plan, contract, map)] -. read by .-> S
  M -. read by .-> C
  B[gigachad board] -. shows .-> F
```

## Design rules

The factory's own rules are in its `AGENTS.md` (`packages/agent-factory`). What they mean for this repository:

- **Two readers, two forms.** What the factory puts into an agent's context (tool results, notices, follow-ups) is
  written for agents and is not changed here. What the user sees is rendered for reading from the event's structured
  data, never by parsing that text
- **The same in every surface.** A factory event has one view model and looks the same in a Pi tab here and in Pi's
  TUI. Readable is the default; a switch shows exactly what the agent has in context
- **Every factory event carries the factory icon**, a notice as much as a tool call
- **The timeline is what happened, in order.** No regrouping. Detail (decisions, merges, rejections, questions and
  the supervisor's answers) lives in the session timeline
- **Above the composer** only what fits without pushing the conversation: the open waves and what waits for a ruling.
  It adds observability, it never replaces a timeline entry
- **Quiet and attention.** What needs a ruling stands out, information is quiet
- **A supervisor run is autonomous.** It never stops for the user; its decisions are recorded and reported at the end
- **Parallel by default.** Waves and tasks run in parallel, also on the same files; contracts settle shared
  interfaces first. The factory, not the supervisor, keeps parallel work in step

## The repositories involved

| Repository | What it is | What it brings |
|---|---|---|
| `packages/agent-factory` | The factory: core, CLI `factory`, tool server for agent threads (MCP), Pi extension with a terminal view | Tasks in worktrees with rounds and gates · waves with one final review and one merge, a task reviewed on its own only with `review: true` · a merge queue per target branch · notices into the session that declared the work · four model tiers (mini, small, big, huge) and a tier per role per project |
| `packages/memory-store` | Memory as plain files: JSON fact lists and markdown documents, reached by CLI, MCP or as a Python library | A plan's memory (`plan`, `run/contract.md`, `map`) every agent of a run reads · the descriptions the board shows for a wave · the host's user memory (genai-host's memory tools and Memory window) · no database, no daemon |
| this repo | The client | Board and task view · factory settings per project · task code and previews · revert of a merged task · `factory.yaml` and `factory/gates.sh` for this repo |

- **Installed as releases.** The running factory is the promoted release (`~/.pi/agent/factory/releases/<sha>`, `current`),
  moved by `bun run promote` in `packages/agent-factory`; a landing that changes a folder the factory runs on promotes it;
  `~/.local/bin/factory` follows `current` and the backend finds `factory` on its PATH
  (`AGENT_FACTORY_CLI` is optional; production: `.docs/deployment.md`, "Provision the agent factory"). Pi loads
  the extension from the same release (`factory/releases/current` in Pi's packages).
  - An open Pi session keeps the release it loaded until `/reload`; the waves and tasks it starts or retries run on the
    current one (a task of a running wave on that wave's), so a promotion needs no reload for them
  - Between a landing that changes a param or an answer of the factory and the promotion of its release, the app's reads that use
    it fail: they keep the last answer and show the error (`parts` of `waves.list`, `all` of `tasks.list`)
  - Which release runs what, failed starts and deletion: `packages/agent-factory/README.md`, "Releases in use"
- **Factory tasks of this repo cannot change the factory.** A factory change is a commit in `agent-factory` (its
  tests: `bun run test`, `bun run types`). A change to the contract between the two needs a commit in both.
- **Contract with gigachad**: the core's actions (`ACTIONS`, `callAction`, the view shapes, see the package's README),
  which the backend reaches by running the `factory` CLI per call.
- **Not installed** (no CLI on PATH, a non-executable one): the backend answers
  `factory_plugin_missing`; the board and a failed start name the link above.
- **The protocol** a supervising agent follows (plan, contract, waves, retro) is the `factory` skill of the user. It is
  not part of either package.

## How a wave runs

From its start, or its wait for other waves, through syncs, conflicts, review and fix tasks to its merge: [planning, "A wave from start to merge"](../packages/agent-factory/.docs/planning.md#a-wave-from-start-to-merge).

- **Stages** of a wave: the frontend takes them from the
  factory's answer types (`agent-factory/answers`, a committed copy in `src/frontend/lib/factory-answers/`, beside `actions.json`, the `factory actions --json` that `factoryParams.test.tsx` checks the UI's call params against, and `action-names.ts`, the `FactoryActionName` union of those actions; `scripts/sync-factory-answers.sh` writes them from `packages/agent-factory` of the same checkout, and the `openapi` check fails while one is stale).
- **Generated models**: an answer with a schema in `packages/agent-factory/src/answer-schemas.ts` has its Python model (`src/lib/factory_client/generated_models.py`) and its published type (`generated-answers.ts`, part of `agent-factory/answers`) generated from it by the same script. The other published types are hand-written in `answers.ts`; an answer Python reads gets a schema, never a hand-written mirror.
- **A task outside a wave** always runs in the fast lane: no reviewer, it merges straight into its target once its gates
  pass. A task state the frontend does not know shows as a neutral "Unknown state".

### Plans and their order

Links between goals, approval, landing, who changes the graph, and what is caught up after a crash: [planning](../packages/agent-factory/.docs/planning.md). The regular catching up is a sweep of the backend ("Parts", Backend).

## Checks (the CI)

One script, three stages. `factory.yaml` on the target branch names the commands; a gate is one argv list judged by
its exit code: 0 pass, 75 broken environment (the task or wave blocks as `infra`, no round is spent), anything else
fails and its summary goes back to the coder.

| List in `factory.yaml` | When | Here |
|---|---|---|
| `gates` | after every coder turn of a wave's task; at the merge of a task outside a wave; on a session's central worktree, uncommitted, before it lands, where its verdict blocks nothing | `gates.sh --changed --reuse --fix lint types`: repairs the changed files, then checks them |
| `task_gates` | what blocks a merge: a session's landing, a wave's task into the wave's central branch, a task outside a wave (after `gates`) | `gates.sh --affected --reuse`: type checks, openapi and only the affected tests; for a wave's task (`FACTORY_OWN_TESTS=1`) only the test files it changed and the comparisons and repository-wide tests its paths can break (below) |
| `merge_gates` | the one full run: once per wave after its review approved (again at its merge only when the target moved; not for a wave that changes no file of a target tip known green); in the background [after a session landed](#workspace-threads) | `gates.sh --reuse --with-changed-desktop` |

```mermaid
flowchart LR
  T[coder turn] --> G[gates<br/>lint, types]
  G -- fail --> T
  G -- pass --> Q[merge into the wave's central branch<br/>its own tests, generated files, manifests,<br/>repository-wide tests]
  Q -- fail --> T
  Q --> A{all tasks done,<br/>upstreams merged?}
  A -- yes --> RV[review<br/>with the target merged in]
  RV -- approved --> MG[merge_gates]
  MG -- fail --> X[wave blocked: gates]
  MG -- pass --> L["wave of a plan: merge commit on the plan's branch<br/>wave without a plan: one commit on the target"]
```

- **`factory/gates.sh`** is the one pipeline: local runs, the factory's gates and the check before a redeploy
  (`AGENTS.md`, "Testing"). Call the same script from any CI added later, so both judge the same thing.
  - Its header comment is the reference: options, what `--changed` and `--affected` select, cores, reuse of passes, reruns, output,
    exit codes, clean-up and what each step checks. Here stands only what it does not say
  - What the factory does with a result:
    - Exit 0: a pass, `flaky` when the trailer (the output's last line, `gate-reruns: ...`) names tests that passed on a rerun
    - Exit 75: the task or wave blocks as `infra`, nothing runs again
    - Any other exit: with a trailer the run counts as it is, without one the factory runs the gate once more, and a pass then
      counts as `flaky`. A gate that was killed or timed out fails without a second run
    - A coder gets back the last 4000 characters of the output: that is why the `failed:` and `rerun:` lines and the trailer stand at its end
  - A reviewer or other reading role runs a test with `factory borrow -- <command>`, as its own folder has no packages
  - `tests/test_gates_selection.py` checks through `--dry-run` which steps and tests a change selects
  - A wave task's merge also checks what would else fail only when the wave lands, each only for the paths that can break it
    (`add_repository_wide_checks`):

    | Check | Paths |
    |---|---|
    | API types against the backend's schema | the app's Python sources, the generated types, the frontend's `package.json` and lockfile |
    | Copies of the factory's answers and the generated models | TypeScript sources of `packages/` and `genai-host/src/`, `agents/`, `bun.lock`, the copies, the frontend's own answer types (`brainstorm.ts`, `factory.ts` and `factoryAnswers.ts` in `src/frontend/lib/domain/`), the generated Python models and the script that writes them |
    | `tests/test_package_manifests.py` | the app's Python sources, the root's and each Python package's `pyproject.toml` |
    | `area-order`, `pi/no-core-import` and `answers` tests of `packages/agent-factory` | its sources (no tests) and JSON files in `src/`, its `package.json` |
    | `agent-contracts`, `role-child` and `tool-server` tests of `packages/agent-factory` | `agents/contracts/*.ts` |
    | `packages/memory-store/ts/plugin-kit.test.ts` | the TypeScript sources of `packages/memory-store/ts/` |
    | `tests/test_deploy_units.py` | `deploy/`, the map explorer's `deploy/`, the backend's and preview gate's launchers, the machine settings' script and reader, `src/lib/foundation/addresses.py`, `tests/shell.py` |
    | `tests/test_factory_answers_copy.py` | `scripts/sync-factory-answers.sh`, `packages/agent-factory/scripts/generate-models.ts` and `generate-answer-tables.ts` |

  - Comparing the test times of two states (`factory/gates.sh --times [RUN]`): the CPU time of an unchanged suite also differs between runs, by a quarter and under load by up to 40 %: compare several runs of
    both states, taken in turn under `factory slot --use measurement`. Leave out the first run in a fresh checkout: the
    Python suite's costs about a fifth more. After it, the number of user instructions (`perf_event_open`) differs by a few
    percent at most and settles a close case.
  - What makes a test expensive, and what to do instead:
    - Every suite: use a real process, server, git repository or database once per behaviour, a stand-in or one shared per file otherwise; wait for an event or use a fake clock, never a fixed pause
    - A fake command that is a bun or Python script starts a runtime per call: play it inside the test process, or write it in shell when the code under test is a shell script
    - Facts of one expensive run, such as a landing or a review, belong in one test, not in a run each
    - A type check inside a test: use the repository's TypeScript 7 (`typescript-7`) or, where the test needs the compiler API, only the libraries the checked files need
    - After replacing something real, break the guarded behaviour once in the source and see the test fail: a fixture without the forbidden thing passes with the rule switched off
    - `packages/agent-factory`: a started task or wave runs detached processes the CPU time misses. Most tests need only its record (`writeRestingTask`, `stubTaskRunners`) or a cheap runner: `workspace/runner-test-kit.ts` does the work of waves, landings and gate proofs inside the test process, `wave/stand-in-runners-test-kit.ts` is only there. `wave/in-process-agents-test-kit.ts` plays a wave's reviewer and orchestrator without a real engine. A wave test of the building alone replaces the review (`skipReview` in `wave/wave-build.test.ts`). A turn that has to stay open is held by a file (`heldBy` of `streamedText`), not by a pause
    - `packages/agent-factory`: a test of the notices calls the factory in the test process (`callInProcess` in `actions/actions-test-kit.ts`), not in a CLI child per look
    - `packages/harness-bridge`: share one Pi service per file, started by `test/support/quietService.ts`: it skips the search through the machine's processes and switches off Bun's garbage collection timer, which keeps idle processes busy
    - `packages/memory-store`: call a command's function in the test process instead of starting the command, and play the commands it starts with `playCommand` (`repo_map/module-map/test-support.ts`)
    - `packages/memory-store`: the test files share at most three processes with their loaded modules (`--no-isolate`), so a test undoes what it changes: environment, working directory, spies, module state. A file that fails in the suite but passes when named alone (`factory/gates.sh FILE`) was hit by another file's leftovers
    - Python: building a FastAPI app per test; use `route_client` (`tests/support/routes.py`). A test that sends hundreds of requests uses `httpx.ASGITransport`, as `TestClient` starts a thread and an event loop per request. Every worker imports every test file, so import a heavy library in the fixture that needs it, not at the top
    - Shell scripts under test (`tests/test_redeploy.py`): replace the `sleep` of a polling loop, and the command it asks, by exported bash functions (`BASH_FUNC_sleep%%` in the environment)
    - Frontend: a file costs more before its first test than in its tests. Keep the tests of one component or hook in one file, run pure logic with `// @vitest-environment node`, import the narrow module instead of a whole tab, and add nothing to `vitest.setup.ts` that only some tests need
    - Frontend: the test files share workers, and `src/frontend/vitest.runner.ts` undoes what a file changed. A test that fails only after another file: await what it starts, and compare with `node_modules/.bin/vitest run --isolate`
- **`factory.yaml` is read from the target's commit**, never from the tree the coder edits. It and `.factory/**` are
  protected: a coder that changes them gets a round to restore them. An invalid file, or an unknown key in it, blocks
  as `infra`; a wave running on an older release [sets unknown keys aside](../packages/agent-factory/README.md#factoryyaml).
- **Hooks**: `after_create` (a new worktree; empty here, `agent-worktree` provides an overlay venv and copy-on-write
  `node_modules`), `after_merge` (in the main checkout after a merge that changed a
  lockfile: installs in place, the dev servers may be running from it).

---

Deeper behavior from here on.

## Parts

- **Core** (the package's `src/core.ts` and the `core-*.ts` modules it re-exports): every factory feature as an action
  over plain JSON: `repos.*`, `branches.list`, `settings.get|set`, `config.get|write|form|save`, `models.get|set`,
  `tasks.list|get|timeline|diff|start|wait|retry|cancel|remove|message`,
  `waves.start|add|get|list|retry|cancel|remove`, `decisions.list`.
  State is plain files under `<agent dir>/factory/` (agent dir: `PI_CODING_AGENT_DIR`, default `~/.pi/agent`): task
  records, wave logs (`waves/<id>.jsonl`, append-only, a wave's state is the fold of its events), per-repo settings
  files, task sessions, `notified.jsonl`. There is no daemon.
- **Runners**: a detached process per task (`bun runner.ts`, runs the task's pipeline on its coder's engine thread) and
  per wave (`bun wave-runner.ts`). With `systemd-run` available each runs in a systemd user scope of its own
  in `factory-agents.slice` (its parent `factory.slice` yields a busy CPU to the user's own programs; runners that stay
  up without work, as the tool server, lie in `factory-agents-standing.slice` inside it),
  outside the unit of whoever started it (the backend, a terminal), so a restart of it leaves the runner running. No
  deploy waits for runners: genai-host starts none, and its restart ends none. A factory update does not wait
  and restarts nothing: a promotion switches `current` (agent-factory `bun run promote`), outside this repo's deploy.
- **Read-only sessions**: a session whose workspace was merged sees it read-only, and so does every process it starts,
  a scope too. An action called there runs again as a service of the user manager, outside that view, and so do the
  runners it starts; without a reachable user manager the call fails and names the view. The session itself, and what it
  runs through `factory slot` or `factory borrow`, stays read-only (`src/base/read-only-view.ts`).
- **Measured commands**: each gate step and `factory slot` command runs in a scope of its own in `factory-heavy.slice`
  and records its CPU time, memory and processes. When it ends, whatever it left running
  has 5 s to clean up and is then killed: a step cannot leave a daemon behind.
- **Core budget**: those commands share one budget of cores per machine; each waits until its cores are free. Uses and
  sizes: `packages/agent-factory/README.md`, "Core budget"
  - Its size comes from the machine file `~/.config/gigachad-bot/machine.yaml`; a change acts at once. Entries and
    defaults: `packages/machine-settings/README.md`
  - Checks go first, then merges, then agents, the oldest first in each. `factory slot --use
    check|suite|probe|measurement -- <command>` names the kind, default `probe`
  - Browsers and app slots book no cores. A CPU quota limits each browser to 2 cores, all together to 4
- **Pi extension** (the package's `src/pi/`): what your own Pi loads. Gives every Pi session the `factory` tool and
  `/factory` commands and delivers notices; `/factory start` runs a task inside that session.
  - A task's pipeline records every step as a `custom` entry in its session file; the task is rebuilt from them after a
    restart
- **Engine** (the package's `src/base/engine.ts`): harness-bridge's Pi engine (`connectPi`), the one engine gigachad
  serves. Every agent of the factory is its thread
  - What a machine needs, how such a thread differs from your own Pi, and the way back to a release with Pi processes:
    the package's README, "Install" and "Agents are engine threads"
  - The factory's threads share gigachad's engine service but stay out of the owner's session lists: the factory
    creates them hidden in the engine, and the backend's sweep adopts no hidden session (`src/lib/threads/factory_sessions.py`).
    They are read in the factory's views. Threads the owner starts himself stay listed
  - **Deploy order**: a landing gets it right by itself (`redeploy.sh landed` deploys gigachad before it promotes); only for
    a promotion by hand (`bun run promote`, `release.promote`) of the release in which every agent is a thread, or of the
    one that creates them hidden, deploy the backend first, else it adopts the agents' sessions
  - **A role that names a new tool of the factory** (`roles/supervisor.role.md`, e.g. `intercom`) needs a release that serves
    it: an older one refuses the whole grant, so a new supervisor chat has no factory tools. Until the promotion after a
    deploy that is short with `redeploy.sh landed`, but lasts to the next catch-up with a full deploy. A rollback of the
    factory past that release needs the role file reverted too
  - Threads run on `pi-bare`, the only harness the Pi engine serves
  - A supervisor thread is known by gigachad's id (binding file, token, `grants.revoke`); `grants.bind`'s
    `engineSession` (the Pi session id of a moved thread) is what every engine call for it addresses
- **Two views of every answer**: the full view (JSON, stable: board, backend, scripts with `factory ... --json`) and
  the agent view (short text lines without paths, timestamps or session ids: the `factory` tool, the MCP tool, the CLI
  by default).
- **genai-host** runs no factory action and no factory session.
- **Session view**: the task view reads an agent's session as a read-only transcript
  (`GET /api/threads/legacy/{sessionId}/items`, the factory's session id), from Pi session files, never imported as threads
  - An agent that ran as engine threads: found through its launch record and `thread.json`
    (`lib/factory_client/factory_agent_sessions.py`); answers its threads' messages, oldest thread first, preceded by
    what its own file holds beside the factory's log entries. 404 with a sentence of its own while no thread file exists
  - Any other session (written before threads): its own file
- **Backend** (`routes/factory.py`, `lib/factory_client/factory_cli.py`): `POST /api/factory/call`
  runs the `factory` CLI once per call (`factory <action> - --call`, params on stdin; an optional `origin` becomes that
  run's `PI_SESSION_ID`), in the release current at that call's start, so no factory update needs a restart; a pass
  through (a refusal keeps the core's `detail`). It stores no factory state and imports no factory module. The CLI
  inherits the backend's environment (unit `PATH` as genai-host's) minus its database and service variables. The runners
  it starts inherit of that only the variables `packages/harness-bridge/src/handedOnEnvironment.json` lists, as with every
  caller: a gate, hook or preview that needs a secret reads it from its file. A backend restart loses a call in flight (`.docs/deployment.md`). Its own parts:
  - a `tasks.start` without `tag` gets the requesting login as its tag (the core would fall back to the host's system
    user), each character the core refuses in a tag replaced by `-`
  - `tasks.remove` of a done task of a wave with a `merged` commit is refused: its code stays, since other tasks of the
    wave may use it, and a new task takes it out
  - reverting a done task's `merged` commit on `tasks.remove` of a task without a wave (`lib/factory_client/factory_revert.py`: a dry run first refuses
    when the task's target is not checked out; when the commit is not on it or is a merge commit; when a revert, merge or rebase is open; and when the revert conflicts with
    later commits or uncommitted changes. A task that merged more than once has only its last commit reverted. Then, once the core removed the task, `git revert` in the repo's
    checkout; last, because the revert reloads the dev server)
  - a task's code read by gigachad (`lib/factory_client/factory_task_code.py`, `GET /api/factory/tasks/{id}/diff`): the landed commit of
    a done task, else the task worktree while it still holds the task's branch, else the branch; nothing is written
    into a task worktree
  - previews of a task (ports 8100-8299, behind `preview_gate.py`, stopped after a successful `tasks.remove`): the
    processes run in an export of the task's code in the preview's state directory, exported at each start (the
    `preview.setup` commands run there before the processes); never in the task worktree
    - a preview runs the task's genai-host, backend, frontend and C4 service; genai-host on its own ports and token files,
      with a Pi engine of its own (`GIGACHAD_ENGINE_DIR`, `.docs/architecture.md`). Only a live
      preview connects to the machine's shared one, which it never restarts or stops
    - its model calls run on the cheap tier of `factory.yaml` (`GIGACHAD_PREVIEW_MODEL`, contract preview-model-pin), in live previews of worktrees too, until somebody picks another model in a model menu of that preview: the pick then holds for all of the preview. A model that a copied chat, a role or a request merely names is no pick, and the menu shows the model that runs. The menus also offer the models of `settings.models`, since the copied data may name none. A thread on a model nobody picked moves to the cheap one with its next message; only messages sent while a turn from before the pin still runs stay on the old model
  - the factory's review preview (`review_preview` in `factory.yaml`, `factory/preview.sh start|stop`, contract
    review-preview): the wave's final review, when the wave's diff touches `user_visible` paths, runs the preview of the wave's central branch's
    reviewed commit under the state key `review-<wave id>` (the value of `FACTORY_TASK_ID`; never a task's UI preview), plus a preview gate of its own on a port of the same range; `start` and `stop` run in a pi-slot borrowed for as long as the preview runs, not in the reviewer's folder
    - its URL, printed by `start` once every process answers, is that gate's loopback origin: the shared gate on 30185
      refuses a browser without Tailnet headers in production
    - `start` gives up 15 s before the factory's `ready_timeout_s` and then leaves nothing; `stop` frees processes,
      ports, database and directory, and exits 0 when nothing runs
  - a made-up plan in a claimed app (`factory/preview_sample_plan.py`, `add_sample_plan`): a running, a blocked and a merged wave
    of the sample repository, through the same folders and stand-in as the owner's plans; `factory/preview.sh plans` replaces it by them
    - The board shows it at once; a thread's factory overview in the sidebar shows it too, under Global once the thread plans itself
  - the owner's plans in a preview (`src/lib/previews/preview_plans.py`): `factory/preview.sh plans <preview url>` feeds a running
    task, review or workspace preview or a claimed app; `start` feeds the review preview, a failure is only reported
    - To see them: start a thread (role `coding`) in the folder the command prints, `<data dir>/plans/repositories/gigachad-bot`,
      which the composer's project picker lists; then Factory, Plans, Graph, Global
    - The brainstorm and its plans' and waves' logs are a copy; tasks, running processes and agents are read live from the
      real factory. A wave's own events after the feeding, and a wave declared since, are missing until the preview is fed
      again, which also drops changes to the copy
    - The factory that reads is the feeding checkout's (`packages/agent-factory`), not the installed release, so a change
      of its answers and the views reading them are judged together
    - Invariant: a fed preview never changes the real factory. `factory/preview_factory.py` stands in for its `factory` command and
      lets through only what the factory's catalogue marks `mutates: false`; approving a plan or changing links writes the
      copy and starts nothing. Everything else is refused, `grants.*` too: a supervisor thread does not start there
    - An approved plan nothing holds back reads as stuck there: the throwaway repository has no `factory.yaml`
    - Limit: an agent of a preview thread on the shared engine (no `GIGACHAD_ENGINE_DIR`) has a shell that still finds the
      real `factory`
  - sample findings in a preview (`factory/preview_findings.ts`): `factory/preview.sh findings <preview url>` writes made-up
    findings of `gigachad-bot` into the preview's own memory store, replacing earlier samples; `start` does it for the review
    preview, a failure is only reported
    - To see them: open the findings in the sidebar beside a thread in a `gigachad-bot` folder
    - Their files open only in the throwaway repository of fed plans, and only when the findings are fed after the plans
  - app slots (`src/lib/previews/app_slots.py`, `factory/preview.sh app`): warm apps that coders, reviewers and orchestrators
    claim with the `app` tool and check with `browser`. One app serves one worktree after the other: a claim checks the
    agent's files out under the running processes and hot reload shows them
    - What an app is lives in `factory.yaml`: `preview.apps` names its processes, each process says what restarts it
      (`restart_on`, and `keeps_running`, which also has live previews start it early), `sync` runs a language's own package manager when its lockfile changed. A new
      language needs a start command, a sync command and its restart paths, no factory code
    - An agent's app is freed with its folder, at the latest after 30 minutes without use
    - A claimed app of `main` holds a mounted git repository with one uncommitted change and a committed `factory.yaml`,
      sample documents (Markdown, LaTeX, PDF, image, notebook), three agent chats and the sample factory plan below
      - All of it comes from `factory/preview_seed.py` (an `on_claim` step), the files from `factory/preview_samples/`
    - A claim and a refresh answer direct links to the app's sample content: an `on_claim` step writes them to
      `{data_dir}/links.json` as `[{name, path}]`, each path appended to the app's URL
    - Unused apps are frozen after 5 minutes, compressed into swap when memory gets short, ended after 30 minutes. While
      CPU (load above the machine's cores) or memory is scarce, they end after 5 minutes. Next to an app in use, another starts only while memory and CPU allow. The memory limits
      are the machine file's `app...Mb` entries
    - An ended app is removed with its ports, checkout and database after 6 hours without use, longest unused first and
      already after 5 minutes while fewer than 20 preview ports are free
    - Replacing a running dev server's whole package folder breaks it: packages are synced in place
  - factory change notices (`lib/factory_client/factory_changes.py`, `WS /api/factory/changes`): one watch of `~/.pi/agent/factory`
    (without `releases`, `cache`, `run-facts` and `gate-progress`, following symlinks only into the factory folder and the memory store) and the memory
    stores' brainstorm logs, sent as `factory_changed` at most once per 500 ms, and once per started watch for what changed
    before it stood. What a read of the factory writes (temporary files, folds, locks no runner holds) is no notice.
    - A notice names what changed in `topics` (`session:<id>`, `task:<id>`, `wave:<first 8 characters>`, `workspace`,
      `brainstorm`, `decisions`, `release`, `other`), derived from the changed paths in `factory_changes.py` alone. Without
      `topics` everything may have changed: an unknown path or a new watch. A new folder or file of the factory home needs
      its entry there, else each change of it makes every view read again
    - Engine threads keep their session files outside the watched folders: the markers `thread-activity/<session id>` and
      `thread-news/<session id>` tell of their news
    - The task, wave and brainstorm lists re-read on every notice. The timeline and transcript of an agent, the decided
      list and the release state follow their topics
    - All re-read after a reopened connection (`lib/client/streams/factoryChanges.ts`). Views of a running agent or
      promotion also repeat every 45 s: a killed runner writes nothing, so no notice tells that its work stopped

    A read that no other view shares follows only the notices of its topics, through `hooks/useFactoryNotices.ts`.
    Views read `tasks.list`, `waves.list`, `brainstorm.get` and `release.status` through `hooks/useFactoryRead.ts` only: one
    shared read per action and params, none while no view of it is visible. What each view reads and how long it rests after
    a notice (10 s, the release status 30 s) is declared in `lib/client/state/factoryViews.ts`.
    The repeated `waves.list` reads name the `parts` they show (its help lists them), since the full answer of a long session is
    megabytes: the board and the inbox `waveRows`, a session `waveRows`, `activeAgents`, `cost` and `brainstormRef`. The parser requires
    each part asked for.
    The board, the phone and the fast lane list tasks and waves as rows (`tasks.list` with `rows`, the part `waveRows`). What a row
    lacks is read by `tasks.get` or `waves.get` when that task or wave is opened, and again once its row moved
    (`features/factory/useFactoryTasks.ts`). A factory before the rows is asked for whole tasks and waves.
    `brainstorm.get` is read with `foldEnded`, without what hangs under ended plans, most of its megabytes. The page
    loads an ended plan's part by `brainstorm.details` once a view asks for it
    (`lib/client/state/brainstormReader.ts`). The Plans tab shows a closed ended plan from the figures the answer gives for it and
    loads it where it is opened (`features/factory/panel/UnloadedPlan.tsx`).
  - `tasks.list` answers the current tasks (its help names the window); only the board's "Show all" and the phone's factory
    channel read the whole history with `all`. Its window for tasks outside waves and the Plans tab's are two constants that must
    agree: `RECENT_TASKS_MS` (`task/task-views.ts` of the package) and `RECENT_DAYS` (`features/factory/panel/fastLaneCards.ts`)
  - A list has one read at a time, and equal reads share one CLI run (`lib/factory_client/factory_cli.py` `factory_read`): each run costs
    the host a CPU core for a second or more, and overlapping ones overloaded it
  - catching up plan starts: at its start and every 5 minutes the backend asks the factory to start the plans that are
    due, per repository with a brainstorm (every registered one with a release whose `repos.list` does not say which).
    One backend process of the host sweeps at a time, another takes over when it ends; a preview backend never does.
    The factory alone decides what is due and never starts a plan twice
  - images attached to a request or message: `POST /api/factory/images` (`lib/factory_client/factory_images.py`, stored in
    `~/.cache/gigachad/factory-images/`), their absolute paths appended to the text for the coder to open
- **Frontend** (`src/frontend/features/factory/`): board, task view (timeline plus a message box), settings, all
  through `callFactory(action, params)`, except the task diff (the backend route above). The task view's shell opens in
  the repo's checkout. `features/pi` shows a session's factory notices and opens its panel
  (`features/factory/panel`), its only import from `features/factory`; the panel imports neither `features/pi` nor the rest of
  `features/factory`; what both need lives in `lib/domain/factory.ts`.
  - The factory answers that `FactoryAnswers` in `lib/domain/factoryAnswers.ts` names pass one parser at the API boundary,
    there too. Its tables (`lib/factory-answers/answer-tables.ts`) are generated from that interface by
    `scripts/sync-factory-answers.sh`: run it after a change of an answer's type. An unknown version
    or shape shows one line in the view that asked, never a render
- **Repo** (`factory.yaml`, `.factory/agents/{coder,reviewer}.md`): hooks, gates, protected paths, preview, role
  prompts.

## A task's lifecycle

```mermaid
stateDiagram-v2
  [*] --> running: tasks.start
  running --> running: a check failed, next round
  running --> waiting_answer: the coder asks
  waiting_answer --> running: tasks.message
  running --> merging: passed
  merging --> done: merged
  merging --> running: conflict or gate failure
  running --> blocked: rounds used up, or infra
  blocked --> running: tasks.retry or tasks.message
  running --> cancelled: tasks.cancel
  done --> [*]
```

1. **Start**: the core makes the task worktree on the task's branch, runs `hooks.after_create` and spawns the runner. A task
   never runs in the repo's main checkout.
2. **Rounds**: coder turn → `gates` → protected-path check. A problem goes
   back to the coder as feedback and opens the next round, up to `maxRounds`.
3. **Pass**: the task merges by itself, a wave's task into the wave's central branch.
4. **End**: `done` (merged, or `no_changes` when the diff is empty), else `blocked` with a reason.

- **Questions**: the coder may ask its partner, the wave's orchestrator or else the supervisor (`intercom`).
  Without a `default` the task waits in `waiting_answer` with its `question`; the answer, or the next `tasks.message`,
  continues the same round. What a message does in each state:
  [A coder's messages](../packages/agent-factory/.docs/planning.md#a-coders-messages).
- **Interrupted**: a task or wave that should be moving but has no live runner. `tasks.retry` / `waves.retry` resume
  it with a fresh round budget.
- **A message to a resting task** opens new rounds. A wave's task can only be continued while its wave is `building`;
  later work goes in through `waves.add`.
- **The coder's prompt** wraps every request with one fixed line: read only what the request names, ignore
  diagnostics about lines you did not change.
- **Tags**: every task has a `tag`, a login or, in a wave, the wave's tag (`plugin/m1/w1`), and may name its plan's
  memory_store (`plan`).
- **Sessions** (a task's log, a reading agent's session folder) live in `<agent dir>/factory/sessions/<repo dir name>/`,
  apart from the user's Pi sessions. Threads of earlier imports stay hidden; the sweep (`src/lib/threads/factory_sessions.py`)
  adopts each settled terminal session the engine does not call hidden and no user owns as a visible thread of the owner.

## Branches

- The target of a task, or of a wave without a plan, is the branch of the supervisor's session; it is not chosen by the user.
- A task worktree is rebased onto its target when a run opens and again at merge.
- What a wave's and a plan's central branch takes in, how both land and [where a plan lands](../packages/agent-factory/.docs/planning.md#start): [planning, "Keeping branches up to date"](../packages/agent-factory/.docs/planning.md#keeping-branches-up-to-date).
- A landed plan is deployed by calling `redeploy.sh landed <kind> <repo dir> <branch> <commit>` of the production checkout; the hook that calls it lives in agent-factory.

## Merge queue

One queue per target branch, in the workspace package `merge-queue`. The turn, retries, batches, the guarded move of a
branch and the state shared with older releases: [`packages/merge-queue/README.md`](../packages/merge-queue/README.md).
The factory says what each step does to its branch.

Where each step of a landing lives (modules under `packages/agent-factory/src`):

| Step | Owner |
|---|---|
| Preparing the branch: committing, bringing the target in, saving a dead task's work | `task/prepare-branch.ts` |
| The landing commits: one commit (task, chat, wave without a plan), goal commits and a merge commit (plan), a merge commit (wave of a plan); replace ref, module map, changelog | `task/landing-commit.ts` |
| Record of who made each landed commit (`<factory home>/landed-commits.jsonl`) | `base/landed-commits.ts` |
| Handing the landing to the queue (`mergeTask`, the only caller of the package's `merge`) | `task/merge.ts` |
| Order per target, retries, batches, when checks run, the move under the merge lock | `packages/merge-queue` |
| `hooks.after_merge` in the main checkout, and which changed files need them | `task/after-merge.ts` |
| Landing a plan, wave or workspace (`landCentral`) | `central-worktree/land.ts` |
| Publishing: push, telling the target's dependents, `hooks.after_land` (`publishLanding`; a lone task's from `task/ops.ts`) | `central-worktree/land.ts`, the push and hook job in `task/land-hook.ts` |

What a task's merge does with the queue:

1. Before queueing: commit the worktree, squash to one commit, rebase onto the target. A conflict → `conflict` round, no place taken.
2. While it waits, a moved target is rebased in. A conflict leaves the queue → `conflict` round.
3. On its turn: the gates of its kind ("Checks"), then the target fast-forwards. A gate failure → `gates` round on the
   rebased branch, nothing merged.
4. After a merge that changed a lockfile, `hooks.after_merge` run in the main checkout.

- `merge_batch` above 1 lets merges with the same gates share one run. Only the whole stack is tested, so a merge can land
  that needs a later one of its batch.
- A process that dies frees its place: a crashed one cannot block the queue.
- Rounds a merge opens count against `maxRounds` like any other. `conflict` and `map` rounds never do: conflict rounds have a limit in a row, a `map` round comes once per task.
- Two parallel tasks editing the same file cost a conflict round each. Order them (`after`) when you declare the wave.

## Review

- **Per task, only when declared with `review: true`** (the orchestrator's or supervisor's choice for work others build
  on): it runs in a reviewer run of its own (own reading folder, own session), at the same time as the other ones; only the cap on reading folders queues them. Every
  review is a fresh thread, a later round's too: it gets the earlier verdicts as text. It also gets the coder's handoff,
  as claims to check against the diff.
- **Earlier findings**: a review is given the rejecting findings its last verdict left open, with the coder's answers (a final
  review: those of all done tasks), and says of each by its id whether it is settled. One that is not keeps its id, rejects
  again, and whoever fixes it reads why. The wave's log holds the answers and the settlements with the review.
- **Per wave (final review)**: on the wave's own change (not what the target and upstream waves brought in, but how it
  resolved them), in a reading folder of its own at the commit with the target merged in; the
  wave holds no pi-slot meanwhile and takes one again for the `merge_gates` after the approval, which run only while its
  branch is still at the reviewed commit (else the review stage runs again). It judges the tasks without a review of their own in full, and how all fit together. Only a wave
  whose one task had its own review and whose UI check is not due skips it; its prompt carries the earlier verdicts as text, it shares no session with the
  task reviews. Its prompt holds the wave's `request` (the supervisor's instructions and invariants) and each done
  task's title; a task without a review of its own adds its request and the coder's handoff (else its last message). No time limit.
  - After an approved final review the next one judges only the wave's own change since the approved commit, and the UI check
    runs only when that change is user-visible. Without such a change (only the target or upstream waves moved) the
    approval holds for the new commit and no reviewer runs.
  - It judges the whole change again after a rejection, once a contract changed (the orchestrator's own `decisions` aside),
    or when a conflict since the approval left no markers, e.g. on a file one side deleted.
- **Folders**, each kind with a cap per machine:
  - pi-slots, with packages: coders, workspaces, a wave's review preparation, suite and merge, borrows; `agentSlots` of the machine file
    `~/.config/gigachad-bot/machine.yaml` (`packages/machine-settings/README.md`)
  - reading folders, bare: reviewer, orchestrator, architect, scout; `FACTORY_READING_FOLDERS`, else by
    memory: 4, from 24 GiB 20, from 48 GiB 60
  - `factory insights` reports per role how long it waited for a folder, and whether the cap on reading folders was reached
- **One reviewer agent per wave** in the views: all review sessions of the wave sum up in its row.
- **UI check**: once per wave, in the final review, on the preview of the wave's central branch (due when `review_preview` is
  declared and the wave's diff touches its `user_visible` globs); it tests the `ui` tests of all the wave's tasks. A
  task review starts no preview.
- **Medium findings of a plan** are fixed by minors tasks (`fixMinors`, default on): at a wave's merge its open medium
  points go into the plan's next wave, where their task starts once that wave's branch holds the merged code, and the plan's last wave gets a closing minors task after its final review
  approved (reviewed on its own, as no final review follows it), then merges after its gates. A minors task answers each
  point by its id in `findings` of `coder_done`: only `fixed` closes one, `rejected` and `left_open` keep it open with
  their reason, and one without an answer goes to the closing task once more. A second final review follows only for a task added since that no reviewer judged, e.g. a conflict's. Points still open at a plan's end stay on
  its list.
- **Verdict**: `critical` and `high` findings reject; `medium` ones pass and are listed with the merged wave.
- **After a rejection** the factory adds a fix task by itself, up to a cap; who rules then: [planning](../packages/agent-factory/.docs/planning.md#a-wave-from-start-to-merge).

## Notices

The factory tells the Pi session that declared a task or wave (`origin`) whatever needs it. Notices sent together start
one turn there at most, and only if one of them needs an answer or tells that a plan, or the last open wave of a tag
group without a plan, has ended, or brings a pool message. No session has to poll.

| Event | Notice |
|---|---|
| a task asks, is blocked or interrupted | the task's block with its question or failure |
| a wave is rejected, its fix tasks are used up and its orchestrator, if it has one, no longer rules | the findings |
| a wave is blocked or interrupted | why |
| a building wave stands still (nothing runs or can start, nobody was asked), after its orchestrator, if it has one, was told | why, which waves wait for it and which action helps; its tasks' own blocks give no notice |
| a wave waits for a cancelled or deleted upstream | which, and how to go on, once |
| the start of a plan that is due is refused | why, once, on a wave of a plan its goals link to (none: no notice) |
| a wave merged | the orchestrator's summary for the user (whole without a click, never folded, starts no turn), the commit range and what the review left open |
| a pool message, to the session that supervises at delivery | sender, text, for a question how to reply ([Messages](../packages/agent-factory/.docs/planning.md#messages)) |
| an architect turn ended, to the session that caused it | the contracts per specification, its proposals and goal conflicts, or the error ([The architect](../packages/agent-factory/.docs/planning.md#the-architect)) |

- Delivered at most once per event, also across restarts (`<agent dir>/factory/notified.jsonl`): claimed before it is sent; a claim
  whose delivery fails is given back and comes at a later look. A pool message is claimed in `message-claims.jsonl`
  instead and waits in its pool until delivered. Two cases lose notices:
  - A process that dies during a look loses that look's notices
  - A session that ends after a retry of interrupted work, before its "retried once" was delivered, loses that notice: giving
    the claim back would retry the work a second time
- Work declared outside a Pi session (the CLI, the board) has no origin: watch the board, or block on
  `factory tasks.wait '{"wave": "<id>"}'`.
- How a session's notifier learns that something is due: [below](#how-a-supervisor-hears-of-news)
- A thread of an agent engine is woken with the notices as text, which the thread views parse
  (`lib/domain/factoryNotices.ts`). Its test reads the factory's published sample notices, so after a rewording run
  `bun scripts/answer-samples.ts` in `packages/agent-factory`, then `scripts/sync-factory-answers.sh`.
- In a Pi tab a notice with a card (`details.card`, version 1; `details.key` names it) shows the card; one without
  (only in old transcripts) its first line that opens to its text (`features/pi/FactoryNotices.tsx`, custom message type `factory-notice`). A
  settled `factory` tool result with a card shows it the same way (`FactoryTool.tsx`), otherwise its row.
- **Cards** (`factoryCard.ts` parses, `FactoryCard.tsx` draws, nothing derived): the factory icon, the title (warning
  ink when `tone` is `attention`, muted when `quiet`), tag, state, progress and cost at the right; opened, its rows,
  findings grouped by severity behind counts (a finding's file opens in the file panel), its text as Markdown. An
  attention card starts open. Kinds: wave, task, scout, proof, contract, decision, action.
- **The switch** (`factoryView.tsx`): readable is the default. Alt+V flips the whole tab to the agent's text (what the
  agent has in context), remembered per tab in `sessionStorage` (`gc.pi.factoryView:<tab id>`); a button on each card's
  row flips that card alone.
- **Orchestrator question**: its card (row next `waves.message`) has an "Answer the orchestrator" button that opens an
  input sending `waves.message` to the wave, which answers the question as the owner's ([Messages](../packages/agent-factory/.docs/planning.md#messages)). The answer is not remembered across reloads: a message the app sends is
  logged as no decision.

### How a supervisor hears of news

Each supervising session has a notifier (`src/actions/notifier.ts`). A look asks the factory once what is due
(`notices.pending`, `src/notify/notice-look.ts`) and delivers it. In Pi's terminal UI it also redraws the panel; only there does a
look build the work tree, not in print, JSON and RPC sessions nor for engine threads. Four things start a look:

| Trigger | When |
|---|---|
| a file changes in a watched folder | 0.5 s after the last change of a burst: the session's scouts and the marker of a pool message for it (`<factory home>/message-marks/`); once it has work of its own also the folders all sessions share (tasks, waves, gate proofs, landing hooks, architects); with the panel also the logs of its brainstorm |
| a factory call of the session itself ends | 0.5 s later, only while it does not watch the shared folders |
| `lookAgainAt` in a look's answer | at that time: a notice is held back until then (blocked tasks that may share a cause), and its falling due changes no file |
| the safety net | every 60 s, and 10 s after a look or delivery failed (a second failure in a row waits for the 60 s) |

- **Rule for a new source of notices**: its writer changes a file in a watched folder, or the look sets `lookAgainAt`.
  Agents' transcripts are not watched, so nothing is noticed by chance along with one. A new source of a session's own work is
  added to `hasOwnWork` in `notice-look.ts`, never derived from the tree, which a session without the panel does not build
- **Work of its own**: tasks, waves (ended ones too), plans, scouts, gate proofs, landing hooks or an open brainstorm. The first look that finds
  some starts the watch of the shared folders, which then stays; a session without any is not woken by the work of others
- **Pool messages** also reach a session nobody looks for (no supervisor binding, no process of its own): the factory's
  tool server checks at its start, when a message arrives and every 60 s that each session with a message due has a
  binding or a delivery record, so that the engine session delivery looks for it. It leaves an open session 5 s to take
  the message itself; a closed Pi in a terminal gets it when it is opened again
- Task news is the marker `<task id>.changed`; another session's task starts no look with it. The removal of a task's
  lock counts too: a runner of an older release, which writes no marker, is heard by it
- Heard only at the 60 s look:
  - the first work of a session started by a factory command in a shell, and a session's only wave when this release cannot read it
  - a runner that died, an agent gone silent
  - a coder that runs the same slow test again and again without a pass (every third such run in a row); in an orchestrated
    wave its orchestrator is told instead, by the wave's runner within 10 s
  - an architect turn that ended on an older release, which writes no marker
  - a scout whose waiting tool call is aborted just after the scout ended: while the call waits, looks leave the scout to it
- The terminal panel shows these up to 60 s late while no news arrives:
  - output tokens and cost of running agents, and the wave and plan sums built from them
  - the time of a running orchestrator or reviewer
  - the note that an agent waits for cores or a slot
- `packages/agent-factory/scripts/measure-looks.ts [factory root] [seconds]` measures looks and their CPU on a synthetic
  store, for this checkout or any installed release
  - With `idle` as third argument: what one running task costs per minute in CPU, reads and whole engine threads read,
    through a `tasks.wait`, a supervisor's notifier and an open board

## Failures

| Reason | Meaning | What to do |
|---|---|---|
| `max_rounds: <trigger>` | the coder did not fix it within the budget | read the timeline, retry or message |
| `infra: <reason>` | a check exited 75, `factory.yaml` is invalid, or a launch failed | fix the environment, retry |
| `merge_failed` | the fast-forward was refused, usually uncommitted edits in the main checkout on a file the merge touches | commit or stash, retry |
| `rebase_failed: …` | a rebase failed without a conflict (deleted branch, untracked file in the way) | fix, retry |
| `review_<status>` | the reviewer gave no usable verdict | retry |
| `pipeline_error: …` | an unexpected error | read it, retry |
| wave `infra` "task … lost the engine" (task `engine: …`) | the engine service, or a thread coder's Pi process, ended during its turn or took no message | see that the engine runs, `waves.retry`: each such coder goes on in its thread |
| wave `conflict` | the factory's own tries did not settle it (two conflict tasks of its review and merge against the same target commit; those of syncs do not count), a conflicting file is protected, which no task may resolve, or its conflict task was cancelled (`waves.retry` then tries again with a new one) | merge what the block names (the target or an upstream wave's branch) in by hand in a worktree of your own, never rebase, run the gates, remove the worktree, `waves.retry` |
| "The factory is not installed (… Export named … not found …)" | the backend cannot run the `factory` command (not on `PATH`/`AGENT_FACTORY_CLI`, or not executable) | install or link the factory release, then retry |
| wave `infra` "its commit message: …" | the orchestrator of a goal's wave gave none that a commit can carry | `waves.retry` asks it again |
| wave `dirty` | a gate or bringing the target in left changed or untracked files in the review worktree | `waves.add` a task that fixes the cause, `waves.retry` |

## Settings and models

Per repo in the `settings` section of its `factory.yaml`, committed on the default branch, overridable per task or wave:
`maxRounds`, `models`, `roles`; `settings.get` answers `{stored, resolved, defaults, source}` (`source` null without a
`factory.yaml` there).
A task keeps the settings it started with; a wave resolves its settings once at `waves.start`.

- **Tiers and roles**: `models` names a `provider/model` per tier (`cheap`, `mini`, `small`, `big`, `huge`; `cheap` runs no agent, only gigachad's small one-shot chores); `roles` names the tier of
  each role: `coder` the tiers a task may use (the last one its default), `reviewer`, `orchestrator`, `scout`,
  `architect` one each. Both resolve per name over the factory's `defaults.yaml`. A wave's task runs on the tier its
  `model` names (one of `roles.coder`, default its last); the reviewer, orchestrator, scouts and architect on their
  role's tier. The orchestrator's default tier is `big`; a wave whose goal names no file or directory of the map runs
  its orchestrator turns on `huge`, whatever the repository set. A stored `roles.advisor` of an older settings file is read by the factory as `roles.orchestrator`.
- **The settings dialog** shows the repository's settings read-only with their source, a value the repository does not set
  marked `(default)`. It edits only the factory models list, which all repositories share: Save stores a changed one.
- **The new-task dialog** overrides the big tier's model for one task.
- **Unsent text** of the new-task dialog, a message to a coder, an answer or a correction stays in the browser until it is sent or
  emptied (`src/frontend/lib/draftStore.ts`); attached images stay until a reload.
- **Factory models** (`models.get|set`): the list of `provider/model` ids tasks and settings may use.

## Observability

- **Board** (sidebar, Pi section, a repository's factory icon; per repository): three columns, Working, Merging,
  Finished. What waits on the supervisor or the user sits in a Waiting block atop Working, absent while nothing waits
  and outside Working's count. The gap between columns is one shared, draggable value
  (`localStorage` `gigachad:factory-column-gap`).
- **Cards on the board**: state, round, blocked reason, the open question, tokens in and out, cost (coder plus reviews).
  Tokens in count cache reads; cost is the provider's figure. Cards in a Pi tab's transcript: [notices](#notices).
- **Waves on the board** (`waveTree.ts`, `WaveTree.tsx`): built from the rows of `waves.list`, read with `tasks.list` on the same
  refresh events; an open container reads its outcome by `waves.get`, a closed one nothing. A wave is a container inside a column (`waveColumn`): `building` (once a task of it is done),
  `reviewing`, `merging` in Merging; a wave that needs attention (`blocked`, a rejected one too, interrupted or stuck) in the Waiting block;
  `merged`, `cancelled` in Finished, closed by default. Inside: its done tasks, a link to the declaring session, the
  outcome (`WaveOutcome.tsx`: reviews newest first with findings and a link to the reviewer's session, failed gate
  runs, the merged commit range). Waves of one column sharing a tag
  prefix are wrapped in one container per prefix segment; a group holding a single wave has no container of its own.
- **Factory overview** (`features/pi/factory/`, `features/factory/panel/FactorySidebar.tsx`): a tool of the left sidebar with the plans of the front thread's
  repository. What is clicked opens beside the tab: a plan, idea, goal or task (`FactoryItemPage.tsx`), an agent (`features/factory/AgentPage.tsx`, by handle, never the
  task view)
  - Its head holds only the promotion of the factory, while commits wait for it, and a planning session's Local/Global switch, which the graph follows (`usePlanScope`)
  - The page beside it (`FactoryPage.tsx`) is the graph of the same plans. Tree and graph light the item whose page is open (`openItem.ts`)
  - Analytics (`FactoryAnalyticsPage.tsx`: `insights` over all waves, or one) opens from the last line of the tree
  - What an agent loads of the repository's map (`FactoryDocs.tsx`) is the Agents list of the repo map, which the repo name in a session's composer opens (`features/pi/repo-map/`)
  - Looking at it changes nothing. A thread becomes a planning session (`brainstorm.open`) only through **Plan in this chat**; until then it sees every plan of the repository
  - A page keeps the thread it was opened from: its changes run as that thread's session, whichever thread is in front
  - Agents open through `agentWindow.ts`, which the phone does not provide
- **Waves in a Pi tab** (`features/factory/panel/useSessionWaves.ts`): the session's waves, active agents, cost and brainstorm from
  `waves.list` (`origin`: the session), one shared read; an agent thread's under every id its work may be recorded by (`features/threads/useThreadWork.ts`)
  - The top bar counts the active agents and adds the factory's cost to the session's; the count opens a list of them, each leading to its page
  - Analytics covers all waves of the machine, also for a session without waves of its own. No view of the frontend draws the agents table of `waves.list`: plans,
    their waves, tasks and agents come from `brainstorm.get` (the factory overview), and a wave outside a plan shows on the board
  - Decisions taken for the owner stand at the end of the overview (`DecidedForYou.tsx`)
- **Brainstorm** (`features/factory/panel/FactorySidebar.tsx`, `FactoryTree.tsx`, `useBrainstorm.ts`): the content of
  the factory overview, from `brainstorm.get`. The session's own brainstorm comes from `waves.list`'s `brainstormRef`
  - One tree (`factoryList.ts`): Waits for you, Being built, Next, Landed since you last looked, Landed earlier, Ideas, Parked. An empty group is absent
    - Waits for you holds open questions and plans to approve; a draft without goals waits for nobody, and a plan that only needs approval stands nowhere else
    - A plan opens to its goals, their tasks with commit, and the agents on them (`PlanTree.tsx`)
  - The last look (`useLastLook.ts`) is kept per device and per list, and moves on when the owner leaves the view: what landed stays new while he reads. A glance under a second does not count
  - A plan's group follows the state of its work node: one that waits stands under Next until a goal of it merged, then under Being built
  - A task outside a wave reads in the tree and on its idea's page by the board's words (`panel/taskLook.ts`)
  - Tree, graph and page, also their links to a plan, share one state look (`nodeLook`) and one progress figure (`NodeFacts.progress`): a plan's done tasks of all, a goal without tasks counting as one
  - An item's page (`BrainstormDocument.tsx`) differs by what it is
    - Plan or idea: its texts, questions, decisions and goals. A landed plan shows its changelog entries, joined by the plan's name (`planChangelog.ts`), or its goal titles without one
    - Goal: what must hold, then its tasks
    - More, folded on each: agents with orchestrator and reviewer, cost, run time, links and commits (`NodeDetails.tsx`), for a plan also the records it came from
  - The owner renames, edits texts in place, deletes (ideas, plans and question, decision, specification lines) and parks or
    unparks an idea, or a plan where its `work` node offers it (a parked plan stands under Parked and waits on nobody);
    every edit takes an optional Reason stored on the log line
  - A Local/Global switch lists the session's own work (default) or every session's in the repo, also records without an
    owner; the core refuses changes to another session's record, except parking and unparking
    an idea or plan, and deleting an idea, which stays with its session
  - The graph of all plans in scope (`FactoryGraphPage.tsx`): a press on a card opens its page and lights its links
    - A wave's link to a wave of another plan is drawn between the two, and ends at the plan's card where that plan is closed
  - Every open question has an `Answer` field: Enter records a decision by the user from the question and its ideas
    (first line the title, the rest the text), Shift+Enter a newline, Esc clears
  - A plan not yet started has an `Approve` button and an `architect` switch; once approved the switch is fixed and
    `Withdraw approval` replaces the button; approval may be written while the start is refused
  - A missed start needs no open client: at its start and every 5 minutes the backend asks for due plans and wakes the
    finding explainers, never in a preview (`src/lib/factory_client/plan_starts.py`)
  - A refused action shows the core's message at its row or page until dismissed (`cardRuns.ts`);
    only the read error stays at the top
- **Timeline** (task view): per round the trigger, the coder's turn (model, tokens, cost, last message), its
  questions, each gate with duration and failed output, the review with findings, the merge.
- **Brief** (task view pane, `taskBrief.ts`): the task's request as markdown, its final message once it is finished,
  then what was said to and by its coder in order: messages sent to it, its questions, the message that ended each of
  its turns, failed gates, rejecting reviews. A click on a coder in the factory overview opens the same text as its page
  (`AgentPage.tsx`).
- **Terminal**: `factory waves.list`, `factory tasks.list`, `factory waves.get`.
- **Logs**: the backend logs failed or slow (> 5 s) genai-host calls; genai-host logs its slow requests and event-loop stalls.
  A runner logs next to its record under `<agent dir>/factory/`.

## Workspace threads

A Pi thread can work in a factory workspace, a central branch with its central worktree, instead of the main checkout (contracts factory-workspaces,
thread-workspaces).

- **What turns it on**: the thread's place sets `worktree: true` (role file, project `.agents/place.md`, global place or
  the thread's own deviation; the nearest layer wins), decided once at thread start
- **What the thread gets**: its own central branch and central worktree from the factory, a live preview of that worktree, and a branch
  icon in the composer row whose popover holds the workspace's state, Diff, Review and Merge
  - Diff opens a panel with the branch's diff against its target; its line comments go to the thread as one review
  - Double-clicking the branch name renames the git branch (`workspaces.rename`, needs a factory release that has it)
  - The thread starts in the folder, as without `worktree`, when it is in no repository registered with the factory, when the
    target branch has no committed `factory.yaml`, or when that says `worktree: false`. A note in the composer row names the last two
  - gigachad registers every mounted repository by itself (`factory_client/mounted_repositories.py`), which alone changes nothing:
    the committed file turns worktrees on. Previews register none, since they share the user's factory state
  - Every other refusal of the factory (no free slot, an older release) fails the thread start, as does a preview that
    cannot be selected; a workspace opened for a start that failed is released again
  - Forks and side questions share their origin's workspace; only the thread it was opened for releases it
  - The binding of thread to workspace lives in the backend's database, never in the factory
- **Setup form**: the first session of a repository without the file asks for it, "Not now" is remembered per browser
  - Its fields come from the factory's tables `KEYS` and `SETTINGS`, so a new key appears by itself (`workspace/config-form.ts`)
  - Save changes only the edited keys and commits only `factory.yaml` on the default branch. It never pushes
- **Keeping up with the target**: the factory merges what passed its checks into every workspace
  ([when and how](../packages/agent-factory/.docs/central-worktree.md#keeping-up-to-date)). What gigachad adds:
  - The backend reports a target that moved without the factory, e.g. by a commit in the main checkout, within about 30
    seconds (`report_moved_targets` in `src/lib/threads/workspace_follow_ups.py`)
  - A session without the factory's Pi extension, or started before a release with it, is synced only when a message
    starts its turn
  - A conflict goes to the agent: between two steps of its turn, in the next prompt or, on an idle thread, as a turn of its
    own that only resolves it (`tell_conflicts`); told again only for
    a further file or when it comes back after being resolved
- **Review and merge on request** (`src/lib/threads/workspace_follow_ups.py`): the user says so in the chat, and the agent calls its
  tools `review_fix_merge` and `merge_now` (`genai-host/src/tools/workspace.ts`). The phone also has a button for each. The backend
  carries on with no browser open and after a restart
  - Only role `coding` has the tools: factory agents and threads without a workspace do not
  - **Review, fix & merge**: the agent hands over a brief of what the user wanted; the button only asks it to. The findings
    come back to it as injected context, never as a user message
    - Changes requested: it fixes the valid findings and has them reviewed again. After the third review without approval it
      stops and the user decides; the backend refuses a fourth until the user wrote or clicked again. A message before that leaves the count alone
    - The review itself failed: nothing was judged, so no fix, report or merge follows. The agent is told why and asks again with
      the same brief. It counts as one of the three reviews, and after the third, or with the merge on hold, the user decides
    - Approved: it fixes what is left, then the merge follows by itself, with the gates
    - Before it goes on it reports each finding as fixed, rejected or left open (`report_fixes`), which the popover links to the finding
    - A finding the next review does not settle stays open under its id, and the popover shows the reviewer's reason. One the agent
      had rejected and whose severity rejects needs the user's decision: the popover asks for it, the user answers the agent in the
      chat, and the popover then shows the decision
    - An approval holds until the worktree or the target changes: asked for again after a called-off merge, the merge follows
      without a new review
  - **Going on by itself**: a task the user wants merged in several steps runs through without them. With each review the agent
    names the work left after the merge (`after_merge`) and is woken with it once it landed
    - With `new_worktree` in a fresh workspace, for work that changes files again. By default in the main checkout, read-only and
      without a slot ([reading sessions](architecture.md#reading-sessions)): to do what needs no file change and report, or
      to summarize the whole session when nothing is left
    - A message by the user after the landing takes the place of that turn; when the agent cannot be woken, a notice says so
    - When the merge fails or is called off with the agent's turn, a notice says that the agent was not woken, and the next merge
      without a new review wakes it. A new review names its own work; a hold or the end of the workspace drops the plan
  - **Merge now**: no review and no gates, for a change that must go live at once (`workspaces.land` with `skipGates`)
    - It takes no turn in the merge queue. A merge at its gates finds the target moved, brings it in and runs them again
    - A conflict still stops it. The full run after the merge is the only check
  - **No merge starts while a session works in the worktree**, Merge now included: it waits, names the sessions it waits for
    (the thread, its forks and side questions) and starts by itself once all are idle
    ([why and how](architecture.md#workspaces)). The agent holds it (`hold_merge`) when the user objects or asks for
    a change, also while the review runs or a failed merge is fixed. `resume_merge` lifts a hold while the review runs. Stopping the answer calls
    off only a merge that already waited for the agent's turn: a running review or fix goes on to its merge. How the turn of a
    fork or side question ends calls nothing off
    - While the merge starts or runs, messages, `!` commands and harness commands read the main checkout and do not delay it
      ([reading sessions](architecture.md#reading-sessions))
  - **A deleted target branch**: sync has nothing to merge, review and merge are refused until the branch exists again. A
    session that continues after its merge goes on from the default branch then, and the user is told
  - **A failed Merge goes to the agent**: when gates, a conflict or a missing commit message stop the landing, the thread gets the failure text
    unchanged; once that turn completed, the landing starts again, at most twice per merge
  - It stops with a transcript notice when the merge still fails after both fixes, the fix turn fails or is interrupted,
    the agent cannot be asked, or the merge cannot be started again
  - A landing that finds nothing to land, a moved target or git trouble ends it without a notice (nothing the agent
    could fix): only the workspace popover shows it
  - A second review or merge is refused while one is under way, the agent's fixes of a failed merge included
- **Commit message**: the agent stores it once its work is ready and anew when the work changes
  (`workspaces.commitMessage`, its context file says how); the landing commits exactly that
  - Without a stored one the thread that did the work is asked, however long it was idle; without a valid answer Merge is
    refused before anything is committed
  - Who writes the messages of tasks, waves and plans: [commit messages](../packages/agent-factory/README.md#commit-messages)
- **Changelog**: every merge the factory makes on the default branch becomes one entry, by day, titled like its commit
  - Written by who did the work: the session's agent (`changelog` of `review_fix_merge` and `merge_now`), the coder
    (with `coder_done`), a wave's orchestrator. Without any text the commit body stands in
  - Always in the repository's log under `~/.pi/memory_store`, which the sidebar's changelog icon shows. Committed as
    `CHANGELOG.md` in the landing itself only with `changelog: true` in `factory.yaml`; never edit that file by hand
  - A missing entry or a failed write never stops a merge. A commit made directly on the branch has no entry
  - Asked on the side: what the session's agent did not store, message or entry, its thread is asked for through
    harness-bridge's `handoff`, without a trace in its conversation. A missing entry alone is asked for only with
    `changelog: true` and while the thread's context is cached; else the message's body stands in
- **What ends a workspace**: a successful Merge (landing), archiving or deleting the thread it was opened for (refused while
  a fork or side question works in it), or parking, which keeps its work on its branch
- **Branch of a new session**: picked in the new session's composer, by default the one the main checkout is on; the
  workspace forks from it and merges back into it, also for every later message
  - Offered are local branches with a `factory.yaml`, without those running tasks and workspaces hold
  - Only the default branch is pushed and deployed by a Merge. Any other one stays local, and a failed full run there
    starts no fix task, whose own merge would push it
- **Session folder**: a session is shown under its repository, never under its slot. It runs in the slot's folder until
  its workspace ended, or a message arrives during the merge, then it is moved to the repository's main checkout
- **Going on after a Merge**: the folder is gone, the conversation stays. Messages, side questions, `!` commands and
  harness commands then read the main checkout, read-only and without a slot
  ([reading sessions](architecture.md#reading-sessions))
  - Only the agent's tool `request_worktree`, or work planned with `new_worktree`, opens a fresh workspace from the target
    and moves the session there, so every Merge is one self-contained change
- **Parking**: a workspace nobody used for one hour is released, so its slot serves other work. Its open work is committed
  to its branch, and the thread's next message goes on there in a fresh workspace (`workspaces.open {from}`)
- **After a Merge** the factory runs `merge_gates` ([Checks](#checks-the-ci)) on the landed commit in the background; the
  merge stands whatever they say
  - The branch icon's label and popover say how the run ended; a failed one turns the icon red and names the factory's
    fix task, which opens as its agent's page
  - A factory release without the full run shows only the merge
- **No turn runs in an ended workspace**: its folder is a factory slot other work may get; the thread keeps one
  transcript notice of the landing or release
  - After a release, `!` commands and harness commands are refused until the next message opened a fresh one: the work is
    on the branch, not in the main checkout. After a landing they read the main checkout
  - Not guarded: removing turns, context reads and dialog answers
  - The end is noticed when the thread's workspace is next read, not pushed by the factory
- **Live preview**: settings in the repo's `factory.yaml` `preview` section; the processes run in the worktree itself, so
  edits hot-reload
  - `preview.app`: the repo offers the preview as the whole window ("open as app")
  - `preview.live.setup`: replaces `setup` for a live preview
  - `preview.live.argv`: per process name (an existing process or `review_gate`), the argv that replaces it in live mode
  - `preview.live.env`: entries that override `preview.env` in live mode; `{user}` is the login name the backend runs under
  - `preview.live.database: copy` (needs `preview.database: true`; default `empty`): the preview works on a copy of the
    development database, in which the tables of `preview.live.without_rows` and all that reference them are empty
    - Source and server: the database `GIGACHAD_PREVIEW_DATABASE_URL` names (unset: the backend's own); it is only read
    - A complete copy is kept with what was written to it, over stops, failed starts, crashes and reboots, until the
      workspace ends; a copy that broke off is dropped. Only a start without a complete copy makes a fresh one
    - Start on fresh data: the button in the preview, `open <preview address> --fresh-data` in an agent's `browser` tool, or
      `POST /api/threads/{thread_id}/workspace/preview/select?fresh_data=true`
    - Before a start on a kept copy the worktree's `db/schema` steps are applied to it. It is replaced when a step fails, or
      when it has one that was edited or taken back; a step only the development database knows is fine
    - Each copy takes the source's size without the left-out tables on this host's disk, also while the preview is
      stopped, and needs 2 GiB free beside it. Where that is short, and when the periodic sweep finds less than 2 GiB free,
      previews that run nothing lose their kept copies, the least recently selected first
    - Data replaced or given up without a request is told in the preview's `data_notice`, until fresh data is asked for
    - Whether a start copied: `state.json` names the process `database-copy` in `processes` while it copies, and only a copy
      writes `database-copy.log` anew
    - The copy runs beside the app: the preview reads `starting` meanwhile, and `failed` with the error when it breaks off
      or an early process ends
    - `setup` and the processes with `keeps_running: true` start before the copy, so they must need no database; the page
      is requested at once, so that it compiles meanwhile. All other processes start once the copy is complete
    - The copying process logs to `database-copy.log` in `$XDG_STATE_HOME/gigachad-bot/factory-previews/live-<workspace id>/`
  - gigachad copies without `assets`, which takes `share_links` along: share links are gone and old uploaded files show
    as missing
  - It also copies without the usage history (`usage_files`, which takes `usage_records` along, and `usage_daily`): that
    was over half of the remaining copy (about 320 of 600 MB) and about 7 s of copying. The whole wait for a start gains
    less, and without a frontend build cache nothing measurable
    - No preview shows the sidebar's usage section, which holds the only way to the usage dashboard, with or without
      these rows (`useIsUsageShown` in `src/frontend/features/navigation/ProviderUsage.tsx`)
    - Figures come only from calling `GET /api/threads/usage/report?refresh=true` on the preview: it reads all of this
      host's session files anew (about 45 s for 26,000 files, 10 GB). They cover this host only and go when the preview
      stops
  - gigachad's live preview also signs in as the backend's OS user and, through
    `GIGACHAD_OWN_THREADS_FILE`, changes only threads it created; the owner's other threads are read-only there
  - **Only the database is a copy** (and the preview's data directory its own): mounted files and factory actions are
    real, the latter unless the preview was fed with the owner's plans (`factory/preview.sh plans`)
  - Every preview calls the factory as a sandbox (`FACTORY_SANDBOX_ENV`, agent-factory's `AGENTS.md`): its reads start no
    background work, and no factory runner inherits its environment
  - A cold start builds the frontend from scratch: the main checkout's `.next` cannot be reused across worktrees (why:
    the comment at `factory.yaml` `preview.live`)
  - Pitfall: live genai-host needs the absolute `{worktree_path}/genai-host` as `--cwd`; `bun --watch` re-applies a relative
    `--cwd` on reload
  - Warm set: per repository the most recently selected previews run, as many as the machine file's `warmPreviews`;
    selecting a further one stops the least recently selected, the selected one always runs; previews of different repositories never stop each other
  - Idle: a preview not selected for 15 minutes stops, checked every 10, unless an agent's browser has it open. The
    browser selects it again every 5 minutes while its tab is in view, so only previews out of sight stop
  - A stopped preview keeps its address, which the agent was told at thread start
  - Once ready, a preview reads `ready` while its processes live, also while one reloads or hangs; HTTP probes run only
    while it starts and when the agent's browser opens it
  - An ended workspace's preview (processes, state directory, database) is dropped by the backend's periodic sweep
    (`src/lib/previews/preview_cleanup.py`), also when nobody opens the thread; it drops nothing while the factory does not answer
  - The same sweep drops the preview of a task that no longer exists, whoever removed it, and a task or review preview
    older than 12 hours since its start, also one in use: a pane closed without Stop or a killed runner left it
- **Needs a factory release with the `workspaces.*` actions**; an older one fails every affected thread start
  - The brief and the agreed commit message need one whose `workspaces.review` takes `brief` and that has
    `workspaces.commitMessage`: before it, a review with a brief does not start and a message cannot be stored
  - A review given earlier findings needs one whose `workspaces.review` takes `earlier`: an older one refuses the call
- **Switch: on for coding threads**: `roles/coding.role.md` sets `worktree: true`, the base role `thread`
  `worktree: false` for the supervisor and every workbench role
  - Not in the project's `.agents/place.md`: a project place file beats a role and would move supervisor threads out of
    the main checkout

## New repo

A repo needs a committed `factory.yaml` once, drafted in either of two ways from the same generator (the package's
`draft.ts`, no model):

- **Plain Pi**: `/factory init` in a session of the repo writes the draft into the main checkout, uncommitted, and
  reports which file the gates were detected from. It refuses to overwrite an existing `factory.yaml`.
  Review and commit it.
- **gigachad**: the setup form (`config.form`), shown by the board of a repo without the file and by its first session.
  Save (`config.save`) commits the file on the default branch. New task stays disabled until the file exists.

Tasks pick it up from that commit on.

- **Draft**: fills the commented template with `gates` (lint, types, format) and `merge_gates` (everything, tests
  included). The highest-level source wins: `factory/gates.sh`, Makefile targets (`lint`, `typecheck`, `check`,
  `test`), `.gitlab-ci.yml` scripts, then `.pre-commit-config.yaml`, `package.json` scripts and `pyproject.toml`
  together. From GitLab CI only lint-like and test-like stages count. Nothing found: the template as it is.
- Add `task_gates` by hand when the repo has a way to run only the tests a change reaches.
- Set the factory models before the first task (`factory models.set`, or `/factory models add <id>`).
