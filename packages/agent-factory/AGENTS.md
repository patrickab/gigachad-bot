# agent-factory

What the factory is and how it works: `README.md`. How plans, goals, links and waves work together: `.docs/planning.md`; read it before a change to how waves or plans start, wait, sync, merge or land, and keep it current with one. Central branches, their worktrees, target sync and workspaces: `.docs/central-worktree.md`; the same holds for a change to `src/central-worktree/` or `src/workspace/`. Its views: `VIEWS.md`. This file holds the rules that every change keeps.

## Design rules

### Two readers, two forms
- **For agents**: everything the factory puts into a model's context (tool results, notices, follow-ups, prefixes) is
  written for an agent: short text, the state, what matters in it, `next:` with the actions valid now. No decoration
- **For people**: everything a user sees (Pi's TUI, gigachad-bot) is rendered for reading, from the
  structured data of the same event, never by parsing the agent's text
- One view model per event kind, one renderer per surface. The surfaces show the same cards with the same content
- The readable form is the default. A switch shows exactly what the agent has in context
- Every factory event carries the factory's icon, whether it is a tool call or a notice
- A timeline shows events in the order they happened. Nothing is regrouped
- Events that need a ruling (a question, a rejection, a block) stand out; information (merged, retried, synced) is quiet
- Whatever of a run reaches the supervisor's context is traceable for the user: the supervisor's answers and
  decisions are events like every other

### Safety
- Nothing lands on a target but a commit that holds the target's tip and passed the gates on exactly that tree: a
  task's one commit rebased onto it, a chat's one commit, a wave's or plan's merge commit (only `workspaces.land` with
  `skipGates` lands ungated). A target only fast-forwards. No feature weakens this, and none adds a second way in
- Whoever approves a change did not write it: the reviewer judges and may start `fix:` tasks, it never edits
- Delivery is exactly once per event, also across restarts
- A step that changes a worktree is all or nothing: snapshot first, restore on any failure
- Never merge text with git's `union` driver: it keeps both versions of changed lines

### Message pools
What they are for: `.docs/planning.md`, "Messages". What a pool guarantees: [`message-pools.md`](../harness-bridge/.docs/message-pools.md).
- One holder: the tool server's process (`src/agents/message-host.ts`). Every other process uses the one client, `src/agents/message-client.ts`; a kind of pool's own functions call neither the client nor the pool tool, they would wait for themselves
- One home of pool names and post addresses: `src/agents/messages.ts`. Nothing else assembles these strings
- Messages are kept in the pools only: no second copy and no second inbox. A task runner's inbox file carries the factory's own words (`/factory` commands, contract notes, review commands), never an agent's, supervisor's or owner's message
- A coder's messages: the task's host alone fetches and confirms them (`src/task/coder-inbox.ts`; the exception is `src/wave/older-coders.ts`) and alone writes the task log. The host is its runner or the user's Pi that holds the task's lock (`src/pi/task-session.ts`), never both. Others say something with `src/wave/coder-delivery.ts`. Whether a question pauses is asked of the pools, never derived from the tool call
- A new kind of pool: its name and address forms in `src/agents/messages.ts`, a `PoolKind` added to `MESSAGE_KINDS` (`src/plan/message-kinds.ts`); the host stays as it is. Its members are computed at each call, never stored

#### Takeover code of the switch from the old coder tools
Each may be deleted once its condition holds on every machine. An "older release" is one without `src/task/coder-messages.ts`.

| Code | Delete once |
|---|---|
| `src/wave/older-coders.ts`, `isOlderTaskRunner` (`src/base/release-roots.ts`), the take-over of queued messages in `src/wave/wave-task-start.ts` | no task or wave runner of an older release lives, and no wave has a pending task with queued messages |
| `takeOverMessage` and `olderMessage` (`src/task/tool-outbox.ts`) | no process of an older release lives |
| the outbox with `takeOverOutbox`, the tools `factory_ask_supervisor` and `factory_note` (`src/task/coder-tools.ts`, `src/actions/agent-tools.ts`) | no unfinished task has a thread granted `factory_ask_supervisor` |
| `postOlderQuestions` (`src/wave/wave-questions.ts`) | no task waits on a question without `questionMessage` |
| `olderMessageTool` (`src/agents/tool-server-runner.ts`) | no unfinished wave or task has a thread granted `factory_message`. The name itself stays: a user's own Pi has the tool under it (`src/pi/pool-tool.ts`) |
| `AGENT_VALUE.orchestratorQuestionTask` (no launch sets it) and its read in `src/actions/agent-tools.ts` | no thread of an older runner is left |

### Calls from a sandbox
- An app's preview runs with scratch state yet calls the real factory. It sets `FACTORY_SANDBOX_ENV` to the
  comma-separated names of the variables that are its own (e.g. `MEMORY_STORE_ROOT`), maybe none
- Such a call answers from what is recorded: it starts no proof, resumes no interrupted land or review, releases no
  idle workspace. The next normal call catches up
- Work it asks for itself (`workspaces.land`, `tasks.start`) runs; no runner or command inherits the named variables or
  `FACTORY_SANDBOX_ENV`, so it calls the factory normally
- The call itself reads them: brainstorm and plans are the scratch store's, never the real ones

### Determinism over memory
- What can be known from state is done by the factory, not asked of an agent: which waves list a contract,
  which files a task has read, when a wave may start, which decisions were taken
- Findings (`report_finding`) and messages to a partner (`intercom`) are tools. No agent needs a shell command or a rule it must
  remember to take part

### Parallel work
- Tasks and waves run in parallel by default, also on the same files. Order comes only from `after`
- Shared interfaces are settled in contracts before work starts; a wave's orchestrator writes contract facts and the
  supervisor changes them (`contracts.apply`), and the factory tells the changed fact to the orchestrators of the
  waves listing it (to the tasks of a wave declared with tasks); each orchestrator judges which of its coders it
  affects
- A plan is declared whole and stays correctable (the brainstorm's specifications, `tasks.update`, `waves.update`, `waves.add`, `contracts.apply`)
- New features register themselves from their own module. A shared table that every feature edits is a conflict
  between every pair of parallel waves
- Docs are written once per wave by one task, from the code as built

### Autonomy
- A run never stops for the user. The supervisor decides, records each decision, and reports them at the end
- A second rejection on one topic becomes a rule in the contract, not another patch

### Formats
- No version fields, no legacy readers, no legacy folders in the code. The one exception: the `version` of the published answers (below)
- Published answers (`waves.list`, `brainstorm.get`, `plans.get`, `agent-factory/answers`) are a wire format whose consumers are older than the factory: change them additively. A break (a removed or retyped path) raises that answer's `version` (a `brainstorm.get` break also raises `waves.list`, which nests it) in `ANSWER_VERSIONS` (`src/answers.ts`) and regenerates `src/answer-shapes.json` with `bun scripts/answer-samples.ts`
- A format change ships with a one-time script `scripts/(migrate|remove|drop|backfill)-<name>.ts` that rewrites the existing files on every store (`~/.pi/agent/factory`, `~/.pi/memory_store`); a wave never deletes it. Promoting a release whose range adds it (`bun run promote`, `src/release.ts`) runs it once ever, from the new release, before that release is checked and becomes current; it does not wait for older runners. A failing script keeps the old release current and is never run again: the supervisor repairs by hand. Until the promotion the landed code runs nowhere, so stored formats and answers change additively: a reader of the release before must still read what the new one writes, or rollback is lost. The supervisor deletes the script in a later commit
- Interfaces between releases: code of one release starts these in another, older or newer (after a rollback). Change them additively: keep the path, the order of the arguments and what an older caller sends and reads
  - `src/cli.ts <action> - --call`: params on stdin, `{result}` or `{error: {code, message, detail?}}` on stdout, `PI_SESSION_ID` the calling session. Holds for the params and results of `waves.start`, `waves.retry`, `tasks.start`, `tasks.retry` (its `message` is not passed on: the caller's own release sends it, as `--call` names no sender) and `plans.start`
  - `src/wave/wave-runner.ts <wave id>`: clears the wave's poke marker once it looks at the wave; the caller takes a runner that ends before that as a failed start
  - `src/task/runner.ts <task id> <session dir> <session id> <inbox> <role> <message>`, with `FACTORY_TASK_LOCK` and `FACTORY_TASK_WAVE` in the env: the caller takes a runner that ends without a new `factory-state` entry in the session as a failed start. The message `/factory messages` (take what waits in the coder's pool) may end without one
  - `src/task/coder-messages.ts`: a release root without this file has runners that fetch no pool message. Never move or rename it
- A runner is spawned by its entry's absolute path in the release's own folder, never through `current`: its command line is the only record of the release a wave runs on, and keeps that release from deletion

### Cost
- Every agent's cost is stored with who caused it. Views show one sum; the split stays in the data
- A reviewer's context holds no diff of an earlier round
- Test runs share the machine: no gate may start processes outside the shared limit

## Simplicity

- Always the simplest and most maintainable solution: little code, easy to follow, one home for each piece of data and one path to read it. A feature that adds a second path beside an existing one, or a copy of data that already lives somewhere, is designed again first
- A fallback exists only for a failure that really happens
- The codebase must stay small enough to keep in one's head: a change that removes code is as welcome as one that adds a feature
- Before writing a helper, grep for its twin in the codebase (`util.ts` holds the factory's helpers; lock and file helpers live in memory-store, which `src/base/lock.ts` and `src/base/util.ts` re-export), Bun and the packages Pi provides: a second copy of a mechanism drifts from the first
- Trust what the factory produced: a schema is checked once, where it is owned; no re-validation, no field-by-field copy, no `?? zero` for a value never null: each extra check is one more rule to keep in step
- No knob, parameter, interface or export without a caller that sets it, and a test is not that caller: each is a path every reader follows and nobody runs
- Throw the error the caller needs where the fact is known: a wrapper that only re-codes an error is one more hop to read
- A function with one caller is inlined unless it names a real concept: a layer of one call only hides the code
- A comment says what the code cannot (a reason, an invariant, a trap): a header of at most about 8 lines, no doc that repeats the name or signature, no history, since a comment that retells the code goes stale with it

## Decision gates

Where a model, tier or thinking level is chosen or whether a stage runs is decided; each is marked `DECISION GATE:` in the code.
- Model of a role: `src/base/settings.ts` `roleModel`; rounds limit: `MAX_ROUNDS_LIMIT`/`maxRounds` setting
- Coder tier per task: `src/base/settings.ts` `coderModels` (spec `model`); change: `src/wave/wave-update.ts` (tasks.update)
- Task models and settings: `src/task/launch.ts` (settings), `src/wave/wave-task-steps.ts` `startLoneTask` (tasks.start run)
- Task tier and thinking level chosen by the supervisor per call: `src/actions/actions-tasks.ts` `tasks.start`; the level set in `src/task/thread-task.ts`; tiers allowed per role: `src/base/settings.ts` `TASK_TIERS`, `taskCoderTier`
- Wave models, rounds, review and thinking: `src/wave/wave-declare.ts` `declareWave`; default level: `src/wave/wave-record.ts` `DEFAULT_THINKING`
- Orchestrator thinking and model: `src/wave/orchestrator.ts` `orchestratorAgent`
- Architect model and thinking: `src/plan/architect.ts` `architectTurnResult`
- Planner model and thinking (the `architect` role's tier, no setting of its own): `src/plan/planner.ts` `runPlannerAgent`
- Reviewer and scout models: `src/wave/review-each.ts`, `src/agents/scouts.ts` `scoutAgent`
- Committer (commit-message writer of a workspace's land): the `scout` role's tier, no setting of its own: `src/task/commit-writer.ts`; a workspace's reviewer runs on the `reviewer` tier: `src/workspace/workspace-review-runner.ts`
- Scout tier: the supervisor's `mini` or `small`, refused for a factory agent's scout: `src/agents/scouts.ts` `scoutTier`
- Types of `spawn_subagent` (scout, explainer) with their parameters and report: `src/agents/subagents.ts`; a new type is a new entry there, plus its role row, agent definition (`agents/<role>.md`) and protocol text
- Whether the architect runs: `src/plan/architect.ts` `architectPending`, `startArchitect`; `src/plan/architect-runner.ts` its one turn
- Thinking level of an approved specification's wave: `src/plan/plan-approval.ts` `startApprovedPlan`
- Which wave stage runs: `src/wave/wave-runner.ts` `step`; orchestrator ruling: `src/wave/wave-record.ts` `awaitsWaveRuling`
- Whether a task gets another round: `src/task/pipeline.ts`

## Tests

Tests are code every later change pays for. Write few, and only ones that would catch a real break.

1. Test what someone relies on, through the surface they use: the state they read, the commit that lands. A test of
   an internal shape or a call order breaks on every refactor and never on a real regression
2. Fake only the boundary you do not own (the model, the network, a CLI), and never write a fake of your own code. A
   test against your own stand-in only proves that you agree with yourself
3. One fact, one test, at the lowest layer that can show it; a table for its cases, not a test per clause. The same
   rule tested at five layers makes every change of it cost five rewrites
4. Never assert wording, the order of logs or argv. Assert the state, and that a secret or path is absent. Wording is
   meant to change
5. Each test owns its world (its dir, its ids, its processes) and waits on events, not on time. Shared globals and
   sleeps collide in parallel runs and flake under load

When a feature or its compatibility path is deleted, its tests go in the same change. A test that pins behaviour
nobody relies on is deleted, not adapted. The kits fake `pi`, git remotes and time; memory-store is the real library under a test root; no test reaches
a model or the network.

## Working on this repository
- A new action is one `action()` call in its namespace module `src/actions/actions-<namespace>.ts`; a new namespace is one line
  in `src/actions/action-loading.ts` with the first segments of its actions' names (a new first segment goes there too); its
  actions, views and notices register from there. A read by `--call` loads its namespace alone in a new process: what only
  another action of it needs and is large is imported in that action's run. One registration serves the CLI and the
  Pi tool. A new action or field updates its spec (summary and params); `README.md` and `VIEWS.md` change only when a
  concept changes
- A namespace module only turns params into typed input and formats the answer. The step an action calls lives in its
  area and takes typed input (no `unknown` param value, no `ActionContext`), e.g. `src/wave/wave-retry.ts`,
  `src/wave/wave-task-steps.ts`
- A new agent role is its definition `agents/<role>.md` at the repository's root (general prompt and built-in tools, nothing
  of the factory), its protocol text `protocol/<role>.md` (what the factory adds; no file when that is nothing), one row in
  `ROLES` (`src/agents/agent-roles.ts`) with its factory tools, and its tools module. Every role list derives from
  that table, a thread's tool grant and limit too. A role hands over by calling the tool of its contract, one file in
  `agents/contracts/` that its factory tools name; neither the definition nor the protocol text holds the format. The
  receiver's check, made with `checkOf` (`src/agents/hand-over.ts`), is named both in `HAND_OVER_CHECKS`
  (`src/actions/hand-over-tool.ts`) and as `handOver.check` of the launch: else a text answer goes unchecked. Every
  launch of an agent goes through `runTaskCommand` or `runRoleChildOnce`, which append its agent record; a reader finds
  an agent's sessions from its records, never from a role's own paths
- No module under `src/pi/` runs an action in process: it calls the core through `factoryCall` or the `factory`
  tool's child (`src/actions/factory-call.ts`)
- No module outside `src/pi/` imports one of `src/pi/` or names a Pi package, types included
  (`src/pi/no-core-import.test.ts`)
- Gates: `factory/gates.sh packages/agent-factory:types packages/agent-factory:test` from the repository root (every test but the end-to-end scenarios). The scenarios (`src/scenarios/`, the real `pi` with a faked model) are the release check: `bun run scenarios`, and `bun run promote` runs them before it switches
- Modules live in one directory per area. A new module goes to the directory of its area, never to `src/` itself:

  | Directory | Holds |
  | --- | --- |
  | `src/base/` | Helpers every area shares: util, locks, detached jobs (`job.ts`), commands, spawn, git, memory store, `factory.yaml`, factory home and release roots, settings and `Schema`, models, the card model (`card.ts`) |
  | `src/pool/` | The machine-wide pools: the one pool, pi-slots, reading folders and the pi-slot they borrow, the core budget |
  | `src/agents/` | What an agent starts with and what it costs: the role table, agent records, launch contexts (composing, records, map parts), prompts, the run of every read-only role child (`role-child.ts`), scouts, metrics, map use |
  | `src/task/` | One task: its state, record, round pipeline, gates, steps that need no wave, runner. The landing: preparing the branch (`prepare-branch.ts`), the landing commit (`landing-commit.ts`), handing it to the package `merge-queue` (`merge.ts`), the `after_merge` hooks (`after-merge.ts`), push and `after_land` job (`land-hook.ts`) |
  | `src/central-worktree/` | What the central branches of plans, waves and workspaces share: fork and clean-up, sync with the target, gate proof, landing. Terms and the rules the kinds differ in: header and `RULES` of `central.ts` |
  | `src/wave-graph/` | Every rule of links between goals and their waves that works on values alone. Stored lines, faults, loops and order (`goal-links.ts`), a batch of changes (`goal-batch.ts`), old links between plans (`links-of-plans.ts`), a goal's current wave, what an upstream holds back and its name (`upstreams.ts`), who waits or is stuck behind what, and why (`waiting.ts`). No git, no store |
  | `src/wave/` | One wave: its record, store and fold, declaration, queue, the lookup of its upstreams (`wave-links.ts`), task start rules and task steps, what it hands to the shared sync, the runner and its build and review stages, orchestrator, contracts, the wave's own fix tasks, the wave's look |
  | `src/plan/` | One plan: its store and state, approval, what refuses a start, its standing, the writes of links and what follows them, the work graph's nodes, landing and its fix waves, what it hands to the shared sync, the wave runner's plan stage, architect, planner, brainstorm, points, feedback, where an agent's findings come from (`report-finding.ts`) |
  | `src/workspace/` | The workspaces of outside agents: their records, when they sync and what their agents are told, land and review steps, the full run after a landing and its fix task, and the runners of the land, review and sync jobs |
  | `src/stats/` | What a run records for the retro: the plan report, cold resumes, tool failures |
  | `src/views/` | The view models every surface renders: cards, tree rows, widget, details, the agent's text, the answers built from waves and plans, the plan card |
  | `src/notify/` | Notices, their exactly-once delivery record, decisions, the supervisors' waiting pool messages, the takeover of an older release's messages |
  | `src/actions/` | The action registry (`ACTIONS`, `callAction`), one module per namespace, the `factory` tool, the threads' tool table, the notifier |
  | `src/pi/` | The Pi extension a user's own Pi loads: task pipeline hooks, tools, TUI. And the shell extension of reading threads |
  | `src/` | The outside contract and entry points only: `core.ts`, `cli.ts`, `answers.ts`, `answer-schemas.ts`, `generated-answers.ts`, `answer-samples.ts`, `detail-text.ts`, `release.ts` |
  | `src/scenarios/` | End-to-end scenario tests and their kit |

  A test file and a test kit live next to the module they test. A runner entry (`src/task/runner.ts`,
  `src/wave/wave-runner.ts`, `src/agents/scout-runner.ts`, `src/agents/tool-server-runner.ts`, `src/plan/architect-runner.ts`, `src/plan/planner-runner.ts`,
  `src/workspace/workspace-land-runner.ts`, `src/workspace/workspace-review-runner.ts`,
  `src/base/machine-sampler-runner.ts`) lives beside the module that spawns it: that module finds it through its own directory.
  Two are started by path from `src/central-worktree/`, which holds no entry since an entry knows all kinds:
  `src/wave/gates-prove-runner.ts` (from `proof.ts`) and `src/workspace/target-moved-runner.ts` (from `sync.ts`)
- Areas import in one direction (the table's order). A module imports only its own tier or a lower one; type-only and
  dynamic relative imports count. `src/area-order.test.ts` holds the tier table and enforces it:

  `base` < `pool` < `agents` < `task`, `central-worktree`, `wave-graph` (one tier) < `wave` < `plan` < `workspace` < `stats`, `views`, `notify` (one tier) < `actions` < `pi` and the entry points

  - `src/central-worktree/` and `src/wave-graph/` never import each other
  - `src/wave-graph/` is pure: of the package it imports only its own directory, `base/util.ts` and `answers.ts`
  - `src/plan/brainstorm.ts` and `src/plan/plan-state.ts` only read and write records and sit in the tier of `task`, so `src/wave/` may import them

  - `src/central-worktree/` knows no kind: what only plans, waves or workspaces know reaches it as a value or a hook on the call,
    and a difference between them is a field of `CentralRules` with its reason, never a branch on `kind`. A new or
    changed field also changes the table in `.docs/central-worktree.md` ("What plans, waves and workspaces differ in")
  - A rule all three kinds share is tested in `src/central-worktree/kinds.test.ts`, once per kind, and nowhere else
  - Code outside `src/central-worktree/` imports its operations from `src/central-worktree/central.ts` alone; the other files are internal
  - Every tier may import the published modules, which import no area: `src/answers.ts` (imports only
    `generated-answers.ts`), `src/generated-answers.ts` (imports nothing), `src/answer-schemas.ts` (the schemas; beside
    `harness-bridge/schema` only `answers.ts`) and `src/detail-text.ts` (`agent-factory/detail-text`, the markdown Pi
    and clients show about a task, orchestrator or review; only `answers.ts`)
  - Entry points are every `src/*.ts` but those four, and the runner entries. A runner entry is its process's
    composition root: it may import every tier and hands the lower modules what they need; no module imports it
  - A lower tier gets what a higher one owns as a parameter from its caller or the composing entry: no registry filled
    by an import's side effect, no dynamic import to dodge a cycle. A type a lower tier needs lives in the lowest tier
    that uses it
  - Only `src/pi/`, `src/actions/`, `src/cli.ts`, `src/wave/coder-delivery.ts` and `src/wave/wave-task-steps.ts` import
    a relative path dynamically, as a quoted literal so the order and cycle checks still read it. They load the rest on
    first use: every session of the user pays for what the Pi extension loads at its start, and every CLI read starts a
    fresh process that pays for all it loads
  - Not checked: tests, test kits, `src/test-preload.ts`, `src/scenarios/`, `scripts/`
- The graph of waves (the links between goals) is changed by supervisors, architects, orchestrators and the planner through one write, `applyGraph` (`src/plan/graph-apply.ts`), which also holds what each may change (table in `.docs/planning.md`, "Reading and changing the graph"). The caller comes from `src/actions/calling-agent.ts`; what agents are told about links has one home, `protocol/goal-links.md`
- A role that only reads gets its folder through `withRoleSlot` (`src/agents/role-child.ts`): a bare reading folder, never a
  pi-slot. What needs installed packages there runs in `withBorrowedFolder` (`src/pool/borrowed-folder.ts`), for that call only
- Wave code is split by concern; a change goes to the module of its concern (each module's header says which). The
  wave runner's stage modules (`src/wave/wave-process.ts`, `src/wave/wave-build.ts`, `src/wave/wave-review.ts`,
  `src/plan/plan-stage.ts`) are imported only by the runner, each other and tests, never by a namespace or domain
  module, the CLI or the Pi plugin
- Run a single test file with `env bun test <file>`: an output filter on some machines rewrites plain `bun test` output
  to a wrong summary
- Tests load `@earendil-works/pi-coding-agent` only at the first call of one of its functions: a module that imports
  another function of it as a value lists it in `src/pi/test-preload.ts`, else tests fail with `Export named … not found`
- Every enumeration has one home; everything else reads it, and a new member is added there and nowhere else. Every
  type and enumeration a client's answer reaches is published by `src/answers.ts`. One with a schema comes from
  `src/answer-schemas.ts` through `generated-answers.ts`, which `scripts/sync-factory-answers.sh` writes: never
  hand-write it in `answers.ts`
