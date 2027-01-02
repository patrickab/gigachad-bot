# agent-factory

Background coding for agents: coding agents build changes in folders of their own, the factory checks them and merges them into a branch. Nobody has to watch.

## Architecture

You tell a **supervisor**, an agent session, what you want, and approve its plan. As a rule each goal of the plan is built by one **wave**: an orchestrator splits it into tasks, and coders execute them.

```mermaid
flowchart TB
    You([You])

    subgraph R["Repository"]
        SA[Supervisor A]
        SB[Supervisor B]
    end

    subgraph P["Plan A and its linked waves"]
        O1[Orchestrator A1]
        O2[Orchestrator A2]
        O3["Orchestrator B1<br/>(linked, from plan B)"]
    end

    subgraph W["Wave A1: a set of tasks"]
        C1["Coder 1<br/>executes a task"]
        C2["Coder 2<br/>executes a task"]
        D["All tasks finished"]
        V{"Review, then tests"}
        F["Fix task"]
    end

    PB[("Plan's branch")]
    T[(Target branch)]

    You <-->|chat| SA
    You <-->|chat| SB
    SA <-->|"goal, contracts / messages"| O1
    SA <-->|"goal, contracts / messages"| O2
    SB <-->|"goal, contracts / messages"| O3
    O1 <-.->|messages| O2
    O2 <-.->|messages| O3
    SA <-.->|messages| SB
    O1 <-->|"task request / handoff, questions"| C1
    O1 <-->|"task request / handoff, questions"| C2
    C1 --> D
    C2 --> D
    D --> V
    V -->|problems| F
    F --> V
    V -->|passes| PB
    PB -->|all waves merged| T
```

**Agents work from files, not from a shared conversation.** The factory writes what an agent needs from them into its prompt. What a coder sends goes to its orchestrator, which passes on what later tasks need (`<root>`: ["Where state lives"](#where-state-lives)):

| What is handed over | Where it lies |
|---|---|
| Goals, the specifications of a plan | the repository's brainstorm, `<root>/<repo>/brainstorm/` |
| Contracts, the interfaces that tasks and waves agree on | the plan's store, `<root>/<repo>/<plan>/run/contract/` |
| Task requests | the wave's log, `wave.jsonl` in the wave's home below the plan's store |
| Handoff notes, what a coder hands over with `coder_done`: what changed and was achieved, the bullets of its [commit message](#commit-messages), what later tasks should know, what became of the findings it was given, and whether it leaves something open (without open points, unfinished work or a finding not fixed it wakes the orchestrator no more once that called its plan complete). A task of an older release has only its last message, which counts as leaving something open. Whoever reviews the task's change in full gets it too, and judges by its figures whether an improvement is worth its complexity | the task's log, as `factory-hand-over` entries |

**A wave is its finished tasks together.** Coders execute them in parallel. The result is reviewed and tested as a whole, fixed until it passes, then merged. How many fixes the factory tries by itself, and who decides then: [planning](.docs/planning.md#a-wave-from-start-to-merge).

- **An architect** is optional: before a plan's waves start it writes the contracts between their goals and sets their links. [When a plan gets one](.docs/planning.md#the-architect)
- **A single task** needs neither plan nor wave: its coder's work merges into the target once its checks passed

| Feature | What it is for | Document |
|---|---|---|
| **Planning**: plans, goals, links, the wave graph, the architect | Many goals built at once, each on what it needs, and landed whole | [.docs/planning.md](.docs/planning.md) |
| **Central branches and worktrees**, workspaces | Where work collects, how syncs keep every open branch up to date, and how a chat edits on a branch of its own | [.docs/central-worktree.md](.docs/central-worktree.md) |
| **Message pools** | Agents and their supervisors write to each other: a coder's questions and notes, answers, what one plan should know of another | [.docs/planning.md](.docs/planning.md#messages) |
| **Merge queue** | Every merge of a task, wave or plan waits for its turn on the branch it goes to; waiting ones share check runs | [`merge-queue`](../merge-queue/README.md) |
| **Checks and review** | What a change must pass, and when | [`factory.yaml`](#factoryyaml); in this repository: [runbook](../../.docs/agent-factory.md#checks-the-ci) |
| **After a landing**: push and deploy | A landed plan goes live by itself | `push` and `hooks.after_land` of [`factory.yaml`](#factoryyaml) |
| **Core budget** | Checks and tests of many agents share one machine | [below](#core-budget) |
| **Findings** | Problems agents notice on the way are checked and explained | [below](#explaining-findings) |
| **Initial context** | Which parts of the map each role starts with and how a handover names them (`reads`). Read before changing what a brief holds | [.docs/initial_context.md](.docs/initial_context.md) |
| **Agents as threads** | What the factory's agents start with, and how a coder is steered | [below](#agents-are-engine-threads) |
| **Views** | What people and agents see of all this | [`VIEWS.md`](VIEWS.md) |

Agents and hosts reach one core (`src/core.ts`) through the CLI `factory` and the Pi extension. Clients also import the published `agent-factory/answers` (answer types), `agent-factory/answer-samples` and `agent-factory/detail-text` (the markdown of a task, orchestrator or review, and a plan's stage).

## Concepts

| Term | Meaning |
|---|---|
| **task** | Driven by a detached runner; role `coder` (default) or `documenter`; outside a wave it merges when its agent ends, unreviewed |
| **round** | A coder turn; in a wave, then gates and, with `review: true`, the reviewer; a failed round returns to the coder, up to `maxRounds` (`conflict` rounds have their own limit); a changed code file without a header comment returns it once per task (the `map` round, not counted), stale notes and overviews never do; `outputStopTokens` blocks it |
| **disputed finding** | A rejecting finding whoever fixes rejected and the reviewer keeps open: the wave's orchestrator rules on it once, before the verdict takes effect. Waived it is closed for good, and a review left without a rejecting finding counts as an approval, its recorded verdict unchanged; upheld it goes back with the ruling's reason. Without an orchestrator or a ruling the rejection stands |
| **gates** | The `factory.yaml` commands a landing must pass |
| **wave** | Tasks on the central branch `<target>-<tag with / as ->`, started once its upstreams are built, reviewed and landed by the runner: in a plan as a merge commit on the plan's branch, without one as one commit on the target; after an approval its review judges only what changed since; a `goal` wave gets an orchestrator (`huge` if goal has no path) |
| **plan, specification** | A plan is approved in the brainstorm; each specification is one wave's goal, built on the plan's central branch. A multi-repository plan lands once every specification is merged |
| **landed history** | What a landing leaves on a target: a clean history, which the factory's git alone connects to the original commits through replace refs under `refs/factory/landed/` ([What a landing leaves](.docs/central-worktree.md#what-a-landing-leaves-on-a-target)) |
| **link** | Goal A needs the result of goal B: A's wave is the dependent, B's the upstream. Goals of one brainstorm, of the same or another plan; an optional reason is for people and decides nothing ([Links](.docs/planning.md#links)) |
| **pool message** | A message, question or answer between coders, orchestrators and supervisors; it binds nobody ([Messages](.docs/planning.md#messages)) |
| **dependency** | A (repository, merged commit) a wave builds on, read-only at `.deps/<repo dir name>` |
| **point** | Something noted that no round acted on, `open` or `closed` |
| **contract** | Facts a wave's tasks work by, in the plan's store; architect and orchestrators write them, the supervisor changes them, a change reaches each wave listing it |
| **map** | The repository's directory overviews and per-file notes, read with `map_read`, by path or folder ID, at a level of detail the reader chooses for each call. Scouts and documenters write it; the pages a wave's own change made stale are updated by scouts the runner sends when the review begins, which nothing waits for. What they do not reach stays marked stale |
| **scout** | A read-only agent answering a task from the map and code, started with `spawn_subagent` (action `scouts.start`) as type `scout`. Whoever starts it may pick `tier` `mini` (lookups), `small` (answers that need judgement) or `big` (hard reasoning over much code), else the `scout` role's tier; `params.form` sets the form of its report, else the usual sections |
| **explainer** | The job that checks and explains reported findings. It is no role: its agent is a scout that writes nothing to the map ([Explaining findings](#explaining-findings)) |
| **subagent type** | What `spawn_subagent` starts, taking one task and returning one report: `scout`, the only type. Defined in `src/agents/subagents.ts`; a new type is a new definition |
| **architect** | An optional agent of a plan that writes the contracts between its goals and sets links, also on goals of other open plans that have not started ([The architect](.docs/planning.md#the-architect)) |
| **card** | The readable form of an event (`VIEWS.md`) |
| **release** | The factory's code as one landed commit; `bun run promote` makes it current, `bun run rollback` the previous. Which one a chat, wave or task runs on: "Releases in use" |
| **workspace** | A chat's central branch and central worktree, in which outside agents edit directly ([Workspaces](.docs/central-worktree.md#workspaces)) |
| **pi-slot** | A folder with installed packages, held by a coder or documenter, a workspace, a wave's review preparation, suite and merge (given back while it is reviewed), or a borrow. Cap: `agentSlots` of the machine file ("Core budget") |
| **reading folder** | A bare worktree at one commit, nothing installed, for orchestrator, architect, scout and reviewer; never takes or waits for a pi-slot. Cap: `FACTORY_READING_FOLDERS`, else by memory (4, from 24 GiB 20, from 48 GiB 60); `insights` reports the waits for a folder per role |
| **borrow** | `factory borrow -- <command>`: how a reading role runs a test: in a pi-slot at its HEAD commit, held only for the command, which also books cores as a `probe`. `factory slot [--use check\|suite\|probe\|measurement] -- <command>` books cores alone (default `probe`) and runs in the caller's folder |
| **central branch** | Forks from a target (the repository's target branch or another central branch), collects work, is kept up with the target and lands on it as a whole: a plan, a wave and a workspace each have one. [How the three differ](.docs/central-worktree.md#what-plans-waves-and-workspaces-differ-in) |
| **central worktree** | The folder where a central branch is checked out: a plan's lies outside the pi-slots, a workspace's is its `path`, shared by all sessions working in it; a wave has none |
| **task worktree** | One coder's own copy, on the task's branch; it merges into the central branch, or for a lone task into the target. No central branch itself |
| **thread** | An agent run in the Pi engine; every agent of the factory is one ([Agents are engine threads](#agents-are-engine-threads)) |

## Invariants every step keeps

- Nothing lands on a target but a commit that holds the target's tip and passed the gates on exactly that tree; only `workspaces.land` with `skipGates` lands ungated. A target only fast-forwards
  - A task and a chat land as one commit, rebased onto that tip
  - A plan lands as one commit per merged wave with a goal and above them a merge commit of the target's former tip (first parent) and the last of them; without such a wave, and for a wave without a plan, as one commit. A wave of a plan lands on the plan's branch as a merge commit
  - The commits of a wave's and a plan's branch are never rewritten: the factory's git takes them for merged on the target ([landed history](.docs/central-worktree.md#what-a-landing-leaves-on-a-target)). The target's first-parent history shows one entry per landing
- Whoever approves a change did not write it; a reviewer never edits
- A wave never waits silently: a resting stage says why
- Every notice is delivered once per key, across restarts; it starts the supervisor's turn only if a plan is done, something failed, an agent asks or a pool message arrives
- A new source of notices changes a file in a watched folder or sets `lookAgainAt`, else it is heard up to 60 s late: [how a supervisor hears of news](../../.docs/agent-factory.md#how-a-supervisor-hears-of-news)
- A central worktree is never merged or deleted while an agent works in it. Plans and waves keep this by design: each of their agents works in a pi-slot or reading folder of its own, at a detached commit or on a task branch, never in the plan's central worktree; a wave has none
- Uncommitted changes in a central worktree are never deleted: a workspace's `release` commits them, and starting a plan whose name still has an old central worktree with such changes is refused, naming that worktree
- Interrupted work is retried once, then goes to the supervisor

## Commit messages

Whoever knows why a change was made hands its message over with their work. The factory builds a commit's text from those stored records and asks no other agent to describe a diff.

| Commit | Written by, and when | Text |
|---|---|---|
| a task's | its coder, with each `coder_done` that ends a round | the task's title, then one bullet per change (`changes`); the last accepted hand-over with `changes` counts |
| a goal's wave | its orchestrator, once the wave passed its review; asked again after a further task that changes what the wave does, and while it has given none | the orchestrator's title and 2 to 5 sentences, then the bullets of the done tasks in merge order, without conflict tasks |
| a wave without a goal | nobody further | the wave's title, then the same bullets |
| a plan's | the architect with `architect_done`; a supervisor writes or replaces it with `brainstorm.call` (the plan record's `commit_title` and `commit_body`), also after the start; the last write holds | title and 2 to 5 sentences, the same in each repository of the plan |
| a chat's | the workspace's agent with `workspaces.commitMessage`, before the landing; else its thread is asked at the landing | as stored ([workspaces](.docs/central-worktree.md#workspaces)) |

- **Titles**: what makes a commit title is told to every writer by `COMMIT_TITLE_RULE` (`agents/contracts/commit-message.ts`)
  - `waves.start`, `waves.add`, `tasks.update` and `tasks.start` refuse a task title that is none. A goal wave's title becomes no commit and needs the conventional form only
  - The factory's own tasks (review findings, conflicts, a red full run) have a plain display name: their coder gives `title`, which then becomes the task's title. A further run of a merged task gives one too, and the task keeps its first
- **A hand-over is refused**, naming the field, for:
  - `changes` missing from a round that ends the work (`[]`: nothing changed; a round stopped at the output limit needs none)
  - with changes: no `title` where the task's title cannot serve, or no `changelog` for a task outside a wave in a repository that keeps one
  - in the title, bullets or sentences: a factory ID or trailer (record IDs such as `plan-12`, UUIDs, `wave`, `task` or the like with an ID or tag, a review round), or a title or body over its limits
  - a goal's or plan's body that is empty or holds a bullet line
- **A coder that hands over nothing**: the commit is the task's title alone
- **A missing message** stops a landing before anything moves
  - A goal's wave blocks (`infra`, "its commit message"): `waves.retry` asks its orchestrator again
  - A plan's landing is refused and its supervisor told once how to write it; that write lets the plan land by itself
  - A wave that has merged is never refused one: without a stored one, as after an earlier release, it has its own title
- Titles that an earlier release recorded are taken as they stand

## Lifecycles

- **Task**: `running` → `reviewing` (a wave's task only) → `merging` → `done`; or `waiting_answer`, `blocked`, `cancelled`
- **Wave and plan**: their stages, what holds them back, conflicts and landing, and who decides what: [.docs/planning.md](.docs/planning.md)

### Releases in use

| Runs | On which release |
|---|---|
| Pi session (chat) | the one it loaded, until `/reload`; its reads and other actions too |
| wave runner | the current one when it starts; kept until the wave rests, so a later poke or retry can move the wave to a newer one |
| task runner | that of its wave's live runner, whoever starts it; without one the current |
| start from a chat (`waves.start`, `waves.retry`, `tasks.start`, `tasks.retry`, an approved plan) | the one its runner will run on, not the chat's: an old chat refuses a `factory.yaml` with a key it does not know |

- A promotion or rollback never stops or moves a live runner or chat
- **Failed start**: a release that cannot run it fails the action, naming the release's commit and the error; there is no fallback to another release
- Nobody waits for the runner of a queued wave, a message or a sync: if it dies at once, the wave or task shows as interrupted
- **Deletion**: only a promotion deletes releases, those built over 30 days ago. It keeps the current, the previous, any that a live runner runs on and any that a Pi session loaded, also before a `/reload`, until that session's process ends

## The supervisor's loop

1. Declare the whole plan: approve its brainstorm plan record (one wave per specification), else `waves.start` per wave with `after`; settle shared interfaces in contracts. A goal that builds on another, also of another plan, links to it; its plan can be approved right away ([why](.docs/planning.md#what-a-link-holds-back))
2. Wait: notices arrive in Pi, else `tasks.wait`; decide from the view's `next:` line: answer, correct, retry after fixing the cause, or cancel
3. At landing read the plan's card, `plans.report`

## Explaining findings

Agents report findings with `report_finding`; the explainer job checks each critical or high one in the code, rates it and explains it, or closes it with a reason. One detached job per repository does so, one run at a time; no `factory.yaml` or registration is needed.

- **Its agent** is a scout on tier `big`, asked for `finding_outcomes` as its answer. Such a scout writes nothing to the map and has no `report_finding`

- **Batches**: a finding is explained at once and alone. When two or more wait as a run ends, runs take up to five until none waits; then a cooldown of 3 minutes gathers new ones and runs them together, or at once when five wait
- **Failures**: a finding a run leaves without a usable outcome waits once more, then stays open with the reason
- **Clean-up**: `explainers.cleanUp` has every open finding of all logs of the repository checked again, up to ten of one log per run; waiting findings go first. A finding missed twice is skipped, so that it ends
- **Restarts**: `explainers.wake` starts the job where work is left; whoever stores a report calls it, and gigachad's backend at its start and every five minutes for all repositories. A job that died in a run takes over that run's agent
- What waits and a requested clean-up are in the findings' logs (`memory-store/exploration`), not in the job's state

## `factory.yaml`

The repository's contract with the factory, read from a target-branch commit, `settings` and `categories_findings` from the default branch's tip. Example: `src/base/factory.template.yaml`.

| Key | What |
|---|---|
| `hooks.after_create` | argv lists run in every new worktree (install packages) |
| `hooks.after_merge` | run in the primary checkout after a lockfile-changing merge. Installs that hold `flock .git/packages.lock` are never copied half done: with that file a pi-slot waits for them and installs its own bun and npm lockfiles |
| `hooks.after_land` | once per landing of a plan, a lone task, or a wave or workspace on the default branch, detached, in the primary checkout; env `FACTORY_REPO`, `FACTORY_BRANCH`, `FACTORY_COMMIT`, `FACTORY_PLAN`. Its end and a refused push are a notice to the declaring session, for a workspace the `thread` stored by `workspaces.changelog`; without one nobody is told |
| `gates` | fast checks (types, lint): after every coder turn of a wave's task and every task's merge |
| `task_gates` | extra commands at every task's merge, after `gates` |
| `gates_at_task_merge` | `false`: a wave task's or workspace's merge runs `task_gates` only (default `true`) |
| `merge_batch` | How many merges waiting for the same target, with the same gates, share one gate run at most (default `1`: each runs its own). A failed batch falls back to a run each |
| `merge_gates` | every check and suite: once per wave, after its review approved (default: `gates`) |
| `protected` | globs the coder must not touch (default `.factory/**`) |
| `worktree` | `false`: sessions of this repository work in the main checkout instead of a worktree of their own (default `true`). A repository without a committed `factory.yaml` gives none either |
| `push` | push a landed target upstream, on the same landings as `after_land` (default `true`). Merged with another host's landing, it first passes the landing's gates again. A landing these refuse stays on the local branch: every later push that holds it has to pass its gates too, also of a landing that skips its own |
| `render_map` | landings commit the rendered map, a wave's and a workspace's only on the default branch (default `true`) |
| `changelog` | landings add to `CHANGELOG.md` (default `false`) |
| `categories_findings` | what agents may report as a finding, name to one sentence; replaces the defaults `security`, `data-loss`, `performance`, `friction`, `wish`. A role's own categories, `findingCategories` of its row in `ROLES` (`src/agents/agent-roles.ts`), add to either; a name in both fails the agent's launch |
| `review_preview`, `preview` | the app the final review checks live if a `user_visible` path changed (`start`, `stop`: argv; `user_visible`: globs; `ready_timeout_s`, default 300), run in a pi-slot borrowed at the reviewed commit; clients only |
| `app_slots` | argv of the pool running the `preview.apps` that coder, reviewer and orchestrator claim with the `app` tool, run in the main checkout; agents see name and `description` (`src/pool/app-claims.ts`) |
| `settings` | repo settings (`maxRounds`, `models`, `roles`, ...) under start overrides |

Other keys are refused by name, with one exception, since a running wave can outlive its release:

- The runner of a wave and those of its tasks, while their release is not `current`, set unknown keys aside. What such a key asks for, also a gate, does not happen there; the supervisor gets a notice that names the keys
- Everything else stays strict, also on an older release (lone tasks, gate proofs, workspace landings, the tool server, the CLI), as do the current release, checkouts without a release link and the places that write the file (`config.save`, the workspace settings form)
- Invalid values are refused everywhere

A gate step exits 0 to pass, 75 for a broken environment, else fails; a failed step reruns once (then `flaky`), unless its last output line, the trailer `gate-reruns: {"flaky": [...], "reran": [...]}`, names what it reran itself. Task gate runs get `FACTORY_BASE` and `FACTORY_CHANGED` (a file of the changed paths; both or neither), a wave task's merge also `FACTORY_OWN_TESTS=1` (only the changed test files); other gate runs run the whole suite.

**Progress of a gate**: whoever watches a landing or full run sees each gate fill up (`src/task/gate-progress.ts`). Nothing has to be set up for that:

- A gate that runs pytest is read from its output
- Any other one can overwrite the file named by the variable `FACTORY_PROGRESS` with one line `<done>/<total>[ <unit>]` while it runs, e.g. `120/340 test files`
- One that does neither is estimated by how long it usually takes

## Core budget

Every gate step, `factory slot` and `factory borrow` command books cores from one budget per machine (`src/pool/core-budget.ts`), waits until they are free and cannot use more (see **Limit**). It gets their number as `FACTORY_TEST_JOBS`; a command inside a booked one books nothing.

- **Machine file**: `~/.config/gigachad-bot/machine.yaml` (`GIGACHAD_MACHINE_FILE` names another) sizes the budget and the pi-slots: `cores`, `reserved`, `suiteCores`, `suites`, `agentSlots`. Path rules, entries and defaults: [`packages/machine-settings/README.md`](../machine-settings/README.md)
- `suiteCores` is what a `suite` or `measurement` books and the most a `check` or `probe` does
- The file is optional. A change acts at once on commands, waiting ones too; on pi-slots from the next lease on, not on one already queued
- An invalid file fails every booking, waiting ones too, and every use of a pi-slot, with an error naming the file and the entry; a gate run then throws and gives no verdict
- **Named tests**: a `factory slot` or `factory borrow` command may name the tests it ran in the file `FACTORY_TEST_REPORT`, one `passed<TAB><name>` or `failed<TAB><name>` per line. The third run in a row of a task's test that failed after more than 60 s, and every third after it, prints a hint on stderr (`src/pool/test-streaks.ts`)
- **Uses**: `check` a step of `gates`; `suite` the other steps of a wave's or plan's landing and of a proof; `probe` those of a task's merge, and `factory slot` without `--use`; `measurement` runs with no other booked command beside it
- **Limit**: the CPU quota of a systemd user scope, also for a command started with `XDG_RUNTIME_DIR` unset or empty (then `/run/user/<uid>` is tried). Without a reachable user manager, `systemd-run` or the kernel's CPU controller the command still books, waits and gets `FACTORY_TEST_JOBS`, but nothing stops it from using more cores; `factory slot` and `factory borrow` then say so on stderr when it ended, a gate step only in its `command` fact (`limited: false`)
- `--use <use>` counts only as the first argument of `factory slot`; `--use=<use>` is not supported
- **Order**: checks, then merges, then agents, the oldest first in each. A later one passes only on cores those ahead cannot use now, and not where it would delay an older one that waited over 1 minute (a suite) or 10 minutes (any other command)
- **Grants**: every waiting process looks once a second and gives cores to all waiters that may start, not only to its own; no daemon. One that dies while granting is replaced by the next look, and what it granted counts as held
- **Waiters of older releases** (a session keeps its release until it is reloaded) take no grants: they start themselves by their own rule and hold up nobody, so newer waiters may pass them, also past that wait
- **Browsers** book nothing and take no cores from commands: a CPU quota limits each to 2 cores, all together to 4

## Install

```bash
git clone https://github.com/patrickab/gigachad-bot
cd gigachad-bot && bun install && cd packages/agent-factory
pi install "$PWD"
bun run promote     # the first release; landings promote the next
ln -s ~/.pi/agent/factory/releases/current/src/cli.ts ~/.local/bin/factory
```

- On PATH: `pi`, `git`, `bun`, `sh`, `awk`, `flock`, `sleep`; optional `systemd-run` (with `setsid` and `tail`: measured commands), `memory-store`, `agent-worktree`; Linux
- A running engine service (harness-bridge's Pi engine), or the key `engine` in `<home>/agents.yaml`; an agent fails when the engine cannot be reached
  - A service too old to start an agent is replaced once no session runs a turn: the agent's start waits for that, without a time limit, and its log says so
  - Without the key: the service that already runs at the default place (`<agent dir>/harness-bridge`, gigachad's) is used, never started or replaced
  - With it: `engine: {agentDir?, stateDir?, piCommand?}`, `connectPi`'s defaults for what is left out; the service of those places is started detached when none runs
- The target branch needs a committed `factory.yaml` (`/factory init` drafts one)

## Agents are engine threads

Every coder, documenter, reviewer, orchestrator, architect and scout is a thread of the Pi engine. It is created hidden, so lists of the owner's sessions leave it out. Compared with your own Pi in a terminal, such a thread has:

- the factory's composed system prompt, not Pi's default one, and no place file, chat extensions, user skills or `AGENTS.md` of yours
- the extensions and tools of `agents.yaml` and its role; of the `builtin:` extensions only codemode, so no `tool_search`
- a shell that finds only the environment variables listed in `packages/harness-bridge/src/handedOnEnvironment.json`, so no secret. The same list holds for the factory's runners and thus for gates and hooks: one that needs a secret reads that one from its file
- provider keys from Pi's logins, not from the environment, where the engine is configured under `engine` and a runner was the first to start it: that engine has the runner's environment
- a `factory` tool answer above 20 KB with its middle removed and the full text in a file the result names
- as a reviewer, a fresh thread for every review, with earlier verdicts as text
- in every role, a scout that judges findings excepted, the tool `report_finding`: what the agent noticed goes, with its task, wave, plan and commit, to the repository's exploration `<repository>/explorations/reported`. Its categories are those of the launch (`categories_findings`)

A task whose thread is gone, or that ran before threads existed, goes on in a new thread, whose first message holds its request and then the message at hand.

**Back to an earlier release** (`cd packages/agent-factory`):

- `bun src/release.ts rollback <repo>` while that release is still `previous`, i.e. one promotion lies between
- `rollback` is a stopgap: the next factory landing on master that changes this package, or a catch-up with another host's, promotes master's release again, and any second promotion replaces `previous`
- Lasting, and the only way once `previous` is another release: land a revert on master (it may conflict with later work); that landing promotes it, with no promote by hand
- No command goes further back than `previous`: `promote` only moves forward. An older release's 30 days installed (`RELEASE_KEPT_MS`, longer while in use) only keep its processes and waves running

## Where state lives

`<agent dir>` is `PI_CODING_AGENT_DIR` (default `~/.pi/agent`), `<home>` `<agent dir>/factory/`, `<root>` `MEMORY_STORE_ROOT` (default `~/.pi/memory_store`).

| Where | What |
|---|---|
| `<home>/tasks/` | per task record, log, lock, inbox (the factory's own words to a runner, never pool messages); `<id>.start`: its start command, written before the record; `<id>.changed`: empty marker, rewritten after each new state, question, block, note, result, timeout or handoff in the task's log, never for transcript content; `<id>.cancel`: a cancel asked for and not yet recorded, removed by whoever completes it or by `tasks.retry`; `<id>.pi`: the process of a user's Pi that works the task itself, written before it takes the lock, counting only while that process holds it; `<id>.launch`: the process that launches the task, whose record exists before its runner, counting the same way |
| `<home>/tasks/index/records.jsonl` | cache of the origin, wave, repository and tag of each task record; a supervisor's look, `waves.list {origin}` and `tasks.list` and `tasks.wait` with a tag or repo choose the records they read by it and add the missing ones. Lines of removed tasks stay and are ignored |
| `<home>/waves/` | per wave a link to its home, lock, log; `<id>.changed`: empty marker, rewritten after each event of its log |
| `<home>/waves/index/origins.jsonl` | cache of the session that declared each wave; a session's lookup of its waves adds the missing ones by itself. Lines of removed waves stay and are ignored |
| `<home>/landed-commits.jsonl` | one line per commit landed on a target, of all repositories: plan, waves, goals, orchestrator, coders and original commits (`src/base/landed-commits.ts`); append only, no cache |
| `<home>/waves/index/ended.jsonl` | cache of the repository, plan and merge commit of each ended wave, by which a commit is recognised as a wave's merge or a plan's landing; the lookup (`waveMerges`) adds the missing ones. Lines of removed waves stay and are ignored |
| `<home>/waves/index/plan-waves-<version>.jsonl` | cache of the few fields the readers of a plan's waves take from each ended wave (`listWavesByStore`), valid while the wave's log is unchanged. Releases that keep other fields have a file of their own; that of an earlier release stays and may be deleted |
| `<home>/cache/brainstorm-waves/<wave id>.json` | cache of what `brainstorm.get` takes from an ended wave, computed again when the wave's log changes or a task of it is removed; safe to delete |
| `<home>/cache/sessions/` | cache of what views show of each session (state, usage, last message), read again when the session's file, threads or activity marker changed; safe to delete |
| `<home>/thread-activity/<session id>` | empty marker per agent session, rewritten while its engine threads have news (at most every 10 s, and when a run ends): readers compare its time and read the threads again only after a change. No notifier watches it |
| `<home>/thread-news/<session id>` | empty file, rewritten as the marker above, but at most once a second and not by questions asked outside the conversation: an app that watches it shows an agent's news at once. No notifier watches it |
| `<home>/architects/` | per plan store (URI-encoded) a folder with the architect's log, turns and lock; `<store>.changed`: empty marker, rewritten after each event of that log |
| `<home>/workspaces/` | per workspace its record |
| `<home>/workspace-reviews/<workspace id>/` | the review job's lock and log; `reviews.jsonl`, one line per finished review; `session/`, the reviewer sessions and the diff each was given |
| `<home>/brainstorms/<URI-encoded primary checkout>` | empty file per opened brainstorm, written by `openBrainstorm`: the seats of the repository pools are found through it, so a supervisor whose session mark moved to another repository keeps its seat |
| `<home>/message-claims.jsonl` | which session is given which pool message: ids and state, never the text (`src/notify/supervisor-inbox.ts`) |
| `<home>/message-marks/` | one marker file per session, rewritten when a message arrives for it, so that its open notifiers look at once |
| `<home>/explainers/<repo>/` | per repository's explainer job its lock, log, `checkout` (the primary checkout) and `queue.json` (the run in progress, batching, cooldown, what a clean-up missed) |
| `<home>/threads/<session>.json`, `supervisors/<session>.json` | a thread; a bound supervisor |
| `<home>/tool-server/` | the tool server's state, `messages.sqlite` with the pool messages included |
| `<home>/agents/<caller>.jsonl` | per agent launch, per task, wave, workspace, plan store or session |
| `<home>/agents.yaml` | per-machine `agents` override |
| `<home>/core-budget/` | the core budget's bookings, held and waiting, and the recorded sizes of commands |
| `<home>/gate-progress/<id>.json` | how far the gates of a running landing (workspace id) or full run (proof id) are; removed at its end, what a killed run left after a week |
| `<home>/run-facts/` | what runs recorded for the statistics: launches, spans, gates, provider events, orchestrator turns, hand-overs; `machine/` the machine facts (below) |
| `<home>/map-use/<UTC day>.jsonl` | which agent was given, read or wrote which part of the repository map, for work without a plan store; a plan's lies in its store as `run/map-use.jsonl` (`src/agents/map-use.ts`) |
| `<home>/repos/`, `releases/` | registered repositories; releases (`current`, previous; `users/<commit>/<pid>` marks a process that loaded the plugin from one) |
| `<root>/<repo>/` (map store) | its map; per plan `owner-notes.md` (appended once per wave at landing) and `run/` (`plan.jsonl`, `plan.fold`, `contract/`, `report.md`) |
| `<root>/<repo>/<plan>/run/landing.json` | only while a plan's landing is unfinished: the commit the target moves to and its goal commits (`goalCommits`: which holds which waves), by which a later call finishes it |
| `<root>/<repo>/<plan>/run/waves/<tag>/<id 8>/` | a wave's home: `wave.jsonl`, `.fold`, `orchestrator/`, `reviews/`, `sessions/`; `landing-commit`, the commit its last try to land was about to move the target to, by which a new runner recognizes a landing a dead one made |
| repository git dir | `factory-merge.lock` (a branch's move), `factory-after-merge.pid` (the `after_merge` hooks; `factory-after-merge.owed` until they passed), `factory-merge-pool/targets/<url-encoded branch>/` (a merge queue per target branch; `batch.json` in it: what its last batch passed or failed); refs `refs/factory/...`, never pushed by a landing, among them `reviewed/<tree>`, every tree a reviewer judged, never deleted; `landed/<landed commit>`, the replace refs of the [landed history](.docs/central-worktree.md#what-a-landing-leaves-on-a-target); `waves/<tag>-<id>`, a landed wave's own commits |
| `<repo>/../worktrees/<repo>/` | worktrees of pi-slots (`slot-<n>`) and reading folders (`read-<n>`), gate proofs, plans' central worktrees |

**Machine facts** (`<home>/run-facts/machine/`, written and read only by `src/base/run-facts.ts`):
- `waves/<wave>.jsonl`, `unscoped.jsonl`: per measured command its use, core booking, CPU, memory and processes; per agent launch readings of the same figures
- `samples/<UTC day>.jsonl`: samples of the machine: time stalled for a core or memory, available memory, agents and heavy commands running
- A figure that could not be measured is null, never 0

**Statistics**: `insights {wave?, from?, to?, split?}` answers from them:
- `machine`, per machine in the window `from`/`to` (default: the wave's time, else the last 7 days): usage per command, role, task and wave, stalled shares, pressure over time, the sampler's own CPU
  - A gate step that ran only a change's own tests is a command of its own, `FACTORY_OWN_TESTS=1 <command>`, here and in the plan report
- `summary`, over all waves only: what stands out in the last 7 days against the 28 before, in words, by the fixed rules of `src/stats/insights-summary.ts`; it states comparisons, never causes
- `handOvers`, per role and path (a tool call; a JSON text only in facts of earlier releases): the turns that expected or allowed a hand-over and what went wrong with them; null when unknown, agents of no wave count over all waves only
- `taskTimes`, per task of the scope: time queued, in the model, tools, tests and review, its rounds, CPU time and cost of the discarded ones
- `measures`, per wave of the scope: time from its orchestrator's start to its merge, with and without waiting for earlier waves, its releases and coder models, cost, wake-ups by reason and reviews by scope
- `comparison`, only with `split` (a time or a factory release) and over all waves: these figures of the merged waves before and after it, per set of coder models; waves on both sides are left out

**Figures for programs**: `factory figures.export - --call` (params on stdin, `{"from"?: <ISO time>}`) answers the same figures as rows with lasting keys: one per finished wave, task, agent, review, workspace review (`workspaceReviews`) and gate run (`src/stats/figures-export.ts`). `reviews.findings` (the same params) answers what those reviews found and what became of it, `reviews.texts` (`{"ids": [1 to 50 review ids]}`) the prompt, patch, tree and report behind them (`src/stats/reviews-export.ts`)
- No agent's `factory` tool offers it
- It holds no free text: a new field is an id, a tag, an enum value, a name of a model, tool or gate step, a number, a time or a flag
- An `id` of a review or gate run is derived from its recorded fact; deriving it differently gives every row its reader stored a second copy

`defaults.yaml`'s `agents` sets the extensions every agent's Pi loads and per role the extension tools, hidden tools and prompt fragments; `<home>/agents.yaml` replaces each key it sets whole.

**What defines an agent**:
- `agents/<role>.md` at the repository's root: its general prompt and built-in tools. It names nothing of the factory and lacks the rules the role shares with others, so a run with the definition alone goes without them
- `protocol/<role>.md`: what the factory adds for this role alone, read as the definition's continuation; the documenter has none. The fast lane gets `protocol/fast-lane.md` in place of both
- `protocol/<concern>.md`: a rule several roles are given, in one file
- Its row of `ROLES` (`src/agents/agent-roles.ts`): which of these files it gets, in which order, and the factory tools it sees
- `src/agents/prompts.ts`: reads each file as one constant and holds text itself only where code needs the value
- `agents/contracts/` at the repository's root: what a role hands over with, one contract per file. Each is a tool of the tool server; what only the receiver can check is a check in the receiver's module, mapped by contract name in `src/actions/hand-over-tool.ts`, the stored hand-over in `src/agents/hand-over.ts`
- What a thread starts with: `src/agents/thread-agent.ts`

The **tool server** (one per machine, on demand) serves a run's token only its granted tools, each call in a child `src/agent-call.ts`. Only `intercom` runs in the server itself, the one holder of the message pools (`src/agents/message-host.ts`); every other process uses `src/agents/message-client.ts`. Orchestrator and coder threads resume across turns; others end revoked.

**Coder threads**:
- `agents/coder.md` and `agents/documenter.md` at the repository's root hold what is special to each and their built-in tools; what both are told stands in `protocol/task-agent.md`, what the fast lane is told too in `protocol/every-task.md`
- The task runner steers the thread through harness-bridge run hooks: a write outside the worktree is denied, between steps it syncs the target and tells the output limits' report or stop, at a run end it runs the round's pipeline
- The coder asks and tells its partner with `intercom`; the runner fetches the coder's messages itself and pauses the task on a question without a `default` ([A coder's messages](.docs/planning.md#a-coders-messages))
- `<dir>/thread.json` maps a task's session to its engine threads; views and cost read them through harness-bridge (`src/agents/thread-transcript.ts`)

**Thread supervisor**: a gigachad thread can supervise over MCP, through CLI-only actions its genai-host calls as `factory <action> '<json>' --call`:
- `grants.issue {role: "supervisor", tools}` answers an unbound grant (`mcpServer` url and header); needs a reachable engine
- `grants.bind {grant, session, engineSession?}` binds it once (`<home>/supervisors/<session>.json`; engine calls: `engineSession`); a tool server restart loses unbound grants: issue anew
- `grants.revoke {session}` drops the session's tokens and binding
- `grants.revoke {grant}` drops one token, bound or not, and the binding with the session's last one; after a tool server restart a bound grant goes by session only
- A second kit server (`supervisor-port`) serves `factory` and `brainstorm` as the Pi supervisor's; `brainstorm.open` comes first
- Notices (`src/actions/thread-supervisors.ts`): one injected context per look, briefs whole, its transcript line at most 500 characters; it starts a turn only for a notice that needs an answer or is marked to start one (needs the harness's `idleContext`)

**Engine session without a binding** (a coding thread that started factory work):
- Its own Pi process delivers its notices while it runs, as in a terminal
- While work it started is open, that process keeps a record `<home>/engine-sessions/<session>.json`. Once the process is gone (idle close, service restart) the tool server delivers through the engine, as injected context, until the session has a process again or nothing is open. For a session without a record and a binding that has a [pool message](.docs/planning.md#messages) due, the tool server writes one that names no process
