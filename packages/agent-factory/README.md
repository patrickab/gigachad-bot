# agent-factory

Background coding for agents. A **task** is one request in its own git worktree and branch: a coder works in rounds, gates check them, a passed round lands on the target. A **wave** is a planned set of tasks on a central branch of its own, landed as a whole. Agents and hosts reach one core (`src/core.ts`) through the CLI `factory` and the Pi extension. Clients also import the published `agent-factory/answers` (answer types), `agent-factory/answer-samples` and `agent-factory/detail-text` (the markdown of a task, orchestrator or review).

## Concepts

| Term | Meaning |
|---|---|
| **task** | Driven by a detached runner; role `coder` (default) or `documenter`; outside a wave it merges when its agent ends, unreviewed |
| **round** | A coder turn; in a wave, then gates and, with `review: true`, the reviewer; a failed round returns to the coder, up to `maxRounds` (`conflict` and `map` rounds have their own limit); `outputStopTokens` blocks it |
| **gates** | The `factory.yaml` commands a landing must pass |
| **wave** | Tasks on the central branch `<target>-<tag with / as ->`, started once its upstreams are built ("Links between goals"), reviewed and landed by the runner as one merge commit; a `goal` wave gets an orchestrator (`huge` if goal has no path) |
| **plan, specification** | A plan is approved in the brainstorm; each specification is one wave's goal, built on the plan's central branch. A multi-repository plan lands once every specification is merged |
| **link** | Goal A needs the result of goal B: A's wave is the dependent, B's the upstream. Goals of one brainstorm, of the same or another plan; an optional reason is for people and decides nothing |
| **plan message** | A stored message to the supervisor of a plan or to the planner; it binds nobody ([Plan messages](#plan-messages)) |
| **dependency** | A (repository, merged commit) a wave builds on, read-only at `.deps/<repo dir name>` |
| **point** | Something noted that no round acted on, `open` or `closed` |
| **contract** | Facts a wave's tasks work by, in the plan's store; architect and orchestrators write them, the supervisor changes them, a change reaches each wave listing it |
| **map** | The repository's directory overviews and per-file notes, written by scouts, coders and documenters, read with `map_read` |
| **scout** | A read-only agent answering a concern from the map and code |
| **explainer** | A scout of role `explainer` (`scouts.start {role}`): on the `explainer` role's tier (`big` by default, no `tier` given), without `report_finding` and `map_write`; its concern is its whole brief. The factory sends one by itself for reported findings ([Explaining findings](#explaining-findings)) |
| **planner** | An optional agent, one per repository at a time, that reduces the links between the goals of open plans ([The planner](#the-planner)) |
| **card** | The readable form of an event (`VIEWS.md`) |
| **release** | The factory's code as one landed commit; `bun run promote` makes it current, `bun run rollback` the previous. Which one a chat, wave or task runs on: "Releases in use" |
| **workspace** | A chat's central branch and central worktree, in which outside agents edit directly (below) |
| **pi-slot** | A folder with installed packages, held by a coder or documenter, a workspace, a wave's review preparation, suite and merge (given back while it is reviewed), or a borrow. Cap: `agentSlots` of the machine file ("Core budget") |
| **reading folder** | A bare worktree at one commit, nothing installed, for orchestrator, architect, planner, scout, reviewer and committer; never takes or waits for a pi-slot. Cap: `FACTORY_READING_FOLDERS`, else by memory (4, from 24 GiB 20, from 48 GiB 60); `insights` reports the waits for a folder per role |
| **borrow** | `factory borrow -- <command>`: how a reading role runs a test: in a pi-slot at its HEAD commit, held only for the command, which also books cores as a `probe`. `factory slot [--use check\|suite\|probe\|measurement] -- <command>` books cores alone (default `probe`) and runs in the caller's folder |
| **central branch** | Forks from a target (the repository's target branch or another central branch), collects work, is kept up with the target and lands on it as a whole: a plan, a wave and a workspace each have one. How the three differ: "What plans, waves and workspaces differ in" |
| **central worktree** | The folder where a central branch is checked out: a plan's lies outside the pi-slots, a workspace's is its `path`, shared by all sessions working in it; a wave has none |
| **task worktree** | One coder's own copy, on the task's branch; it merges into the central branch, or for a lone task into the target. No central branch itself |
| **thread** | An agent run in the Pi engine; every agent of the factory is one ([Agents are engine threads](#agents-are-engine-threads)) |

## Invariants every step keeps

- Nothing lands on a target but a commit that holds the target's tip and passed the gates on exactly that tree; only `workspaces.land` with `skipGates` lands ungated. A target only fast-forwards
  - A task and a chat land as one commit: a task's rebased onto that tip, a chat's after the tip was brought into its branch
  - A wave and a plan land as a merge commit of the target's former tip (first parent) and the branch's last commit: their commits are never rewritten, and the target's first-parent history shows one entry per landing
- Whoever approves a change did not write it; a reviewer never edits
- A wave never waits silently: a resting stage says why
- Every notice is delivered once per key, across restarts; it starts the supervisor's turn only if a plan is done, something failed, an agent asks or a plan message arrives
- A new source of notices changes a file in a watched folder or sets `lookAgainAt`, else it is heard up to 60 s late: [how a supervisor hears of news](../../.docs/agent-factory.md#how-a-supervisor-hears-of-news)
- A central worktree is never merged or deleted while an agent works in it. Plans and waves keep this by design: each of their agents works in a pi-slot or reading folder of its own, at a detached commit or on a task branch, never in the plan's central worktree; a wave has none
- Uncommitted changes in a central worktree are never deleted: a workspace's `release` commits them, and starting a plan whose name still has an old central worktree with such changes is refused, naming that worktree
- Interrupted work is retried once, then goes to the supervisor

## Lifecycles

- **Task**: `running` → `reviewing` (a wave's task only) → `merging` → `done`; or `waiting_answer`, `blocked`, `cancelled`
- **Wave**: `queued` → `orchestrating` → `building` → `reviewing` → `merging` → `merged`; or `blocked` (`conflict`, `gates`, `dirty`, `infra`, `review_failed`, `rejected`), `cancelled`
  - A wave is **built** once all its tasks merged into its central branch. A wave that waits for it then starts, cut from the target, with the upstreams' branches merged in before its first task or orchestrator turn; what an upstream still changes follows by the syncs
  - It is reviewed and merges only once all its upstreams merged and their last commits are in its branch; until then it is `building` and says what it waits for
- **Plan**: `declared` → waves merge (open minors: minors tasks) → `landed`, or `landing_failed` (a fix wave, then landing again)
  - A conflict of the plan's branch with its target gets a fix wave as soon as a sync meets it, also before any wave of the plan merged (`src/plan/plan-fix-waves.ts`)
    - It starts at once on the plan's branch, without a gate proof, and does not count towards the limit of fix waves, which holds for the other landing stops
    - One conflict is worked on at a time; while its fix wave is open, the plan's other waves can be started and retried
    - A cancelled one is not declared again for the same commit: the landing then fails naming the conflict. A conflict in a protected file declares none

### Links between goals

- **A link stands on a specification** (its goal), in its field `after` (`<specification id>[: <reason>]` per line), and names a goal whose result it needs, of the same or another plan. No plan waits for another as such; its waves do
  - A goal's upstream wave is the newest one serving it that is not cancelled, else the cancelled one
  - A wave that serves no goal (a fix wave, one declared without a plan) keeps `after` in its own record and may name only waves of its own plan there
  - Refused: a malformed line, an unknown goal, a goal linked twice or to itself, goals or plans that would wait for each other in a loop

- **The whole graph** of the open plans (not landed, cancelled or parked; drafts included) is read with `graph.get` (namespace `graph`, `src/plan/graph.ts`): each goal with its current wave, whether that started, and its links; its `revision` names the records it was read from
- **One goal in full** is read with `graph.goal`: its specification, links and contract names, or one of those contracts, word for word
- **An orchestrator** has, in the brief of an orchestrating turn, an index of the waves around its own: those of its plan and those linked to it through the chain, one line per goal or wave without a goal, with its state and contract names. It reads their texts with `graph.goal`
- **Changing the graph** in one batch is `graph.apply` with that `revision` (`src/plan/graph-apply.ts`): links added and removed, goals that have not started moved to another plan, each with a reason
  - All of it is written or nothing, judged on the state the batch ends in; a refusal names every fault
  - A refusal starting with `stale:` means that a goal or plan the batch touches was written after the revision: read `graph.get` again and rebuild the batch. Changes elsewhere never make it stale
  - A moved goal loses its queued wave without a cancel notice and gets a new one in the other plan; both plans have to be approved, or neither
  - Who may change what; the caller's role comes from its session or agent values, never from a parameter, and any other role is refused. A link may point to a started goal or a goal of any open plan:

| `graph.apply` by | Adds and removes links of | Moves |
|---|---|---|
| supervisor | any goal of an open plan | any goal that has not started |
| architect | goals of its own plan | none |
| orchestrator | goals its own wave serves | none |
| [planner](#the-planner) | goals that have not started | goals that have not started |

| Step of the dependent | Upstream in the same repository | In another repository |
|---|---|---|
| wave starts | built | merged there |
| wave merges into its plan | merged into its plan | merged there |
| plan lands | same plan: merged; other plan: the landing plan's target holds its merge | merged there |

- **A held landing** records no failure; it goes on by itself once the links allow it, and `plans.finish` is refused until then
- **Changing links** (a write of the specification) works until the dependent's plan has landed and takes effect with the write (`src/plan/link-changes.ts`)
  - A removed link holds nothing back any more, but takes no code back: what the wave holds of the upstream stays in its branch and counts as its own change
  - Removed after the wave merged into its plan, the code lands with that plan; the supervisor is told if it is another plan's code that the target does not hold yet
- **Plan records' own `after`** (links between plans, written by an earlier release) is turned once into links of goals before a start (`src/plan/plan-links.ts`)

| State | A plan that |
|---|---|
| `draft` | is not approved |
| `waiting` | has started, but only links hold it back now: the start or merge of its waves, or its landing; a linked draft still needs its own approval |
| `ready` | is approved and about to start |
| `running` | has started and is not finished |
| `done` | has landed; a store left without waves and specifications is not waited for |
| `cancelled` | ended without a result: all its waves were cancelled |
| `stuck` | needs someone to act, e.g. after a failed landing, a refused start or an architect cut off three times in a row, with a repository still to land whose folder is gone, or held back by a goal whose wave is blocked or was cancelled, or that was deleted |

- **Approving starts the plan**, whatever its goals link to; no chat or supervisor has to be open
- **The approval decides where the plan lands** in the brainstorm's repository: on the branch the approving session's workspace lands on, else the one checked out then; approving again before the start decides anew. In another repository it is the branch checked out at the start
- **A cancelled upstream wave or deleted goal** cancels nothing: the dependent keeps its work and waits, and its supervisor is told once. It goes on once a new wave serves that goal or the link is removed. A wave without goals whose `after` is fixed by a started task can only be cancelled
- A wave is not removed while a goal of a plan that has not landed links to its goal
- **A started plan's approval is history** and cannot be edited
- **Missed starts**: every landing starts the plans then due, and `plans.start` without `plan` catches up what was missed; gigachad's backend calls it regularly. Repeated or simultaneous calls never start a plan twice

| Who | Decides |
|---|---|
| owner | the brainstorm: ideas, questions, decisions, specifications; approves a plan |
| supervisor | declares and corrects waves, answers, changes contracts, retries, approves, cancels; all recorded |
| architect | the contracts between a plan's specifications, when asked |
| planner | links between open plans' goals and which plan builds a goal that has not started, when a supervisor starts it |
| orchestrator | a goal wave's tasks and contracts; answers coders; rules on a block or rejection twice, then the supervisor |
| coder, documenter | the change; ask and note |
| reviewer | approves or rejects; blocker and major findings start a round or a `fix:` task |
| factory | everything state decides: starts, merges, landings, where a notice goes |

### The planner

An optional agent (`src/plan/planner.ts`) that reads the graph, the goals of the asked plans and the code, and unlinks, links and moves goals so that more is built at the same time. Nothing starts it by itself, and no approval, wave or landing waits for it.

- **Worth calling** when several open plans link to or block each other; never a step every plan needs
- **Calling it** (a supervisor's `factory` tool, or `factory planner.start '{…}'`): `planner.start {repo?, plans?, request?}` answers at once and the run goes on in the background; `planner.get {repo?}` shows the latest run
  - `plans`: names or record ids, at least two open plans; default all of them. `request`: what to look at
  - One run per repository at a time (`busy`)
  - A run is `running`, `done`, `failed`, or `interrupted` when its process died without an end; the next start is free
- **A run** is a fresh session on the `architect` role's tier, in a reading folder at the tip of the target branch. It reads the [plan messages](#plan-messages) waiting for the planner, which count as taken only once it ended `done`
- **Changed plans are told** by the factory, one plan message per plan the run changed (both plans of a move): the net changes, their reasons and how to object. Also after a failed run; an interrupted one may have told nobody, and a plan no session supervises is only logged
- **The end is told** to the session that started the run, as one notice ([VIEWS.md](VIEWS.md)); a start from the command line tells nobody
- **What it may not do** it proposes, e.g. splitting a goal; goals that contradict each other it names for the owner to decide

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

## Target sync

Every branch merges the one it lands on: repository target → plan's central branch → wave's central branch → task worktree; a lone task and a workspace merge their own target. A wave's task never merges the repository target directly, so its diff stays its own.

Plans, waves and workspaces follow their target by one rule, in one run, started by one trigger (`src/central-worktree/sync.ts`):

- **One rule for which commit is merged**: a look that starts at a branch, or meets a target that is no open central branch, merges that branch's tip into what lands on it only when its `targetGate` is green; the tips of the other central branches and of a branch's sources (further branches it builds on) merge as they are. A workspace's own look (between two steps, `workspaces.sync`) starts at its target
- **One run**: `syncDependents` brings a branch's tip to every plan, wave and workspace that has it as target or source, then theirs to what builds on those, each once and after all it builds on: a workspace on a plan's central branch follows the plan's target too. A failed sync is logged and holds back no other branch, a conflicting target or source none of the branch's others. Announcements during a run end in one further run
- **One trigger**: `targetMoved` (a branch moved or its proof passed) starts that run detached. A wave runner's step reports through it when the tip of its repository target or, while the wave takes syncs, of its own central branch changed since its last report
- **Sources**: only waves have them, one per built upstream of the same repository, in this plan or another (`waveSources` in `src/wave/wave-queue.ts`)
  - An open upstream hands in its central branch, a merged one the ref that keeps its last commit
  - None for a wave or upstream of an earlier release that copied or squashed the work (a wave on a stack commit, an upstream that landed squashed): it comes through the target
- **When a branch may be merged into**: a plan until it landed; a wave from its start until its review begins, which judges a fixed diff (its own review and merge still bring in the target and its sources); a workspace while its agents rest or between two steps of its own turn, without staged changes
- **Who is told, who settles a conflict**: a wave's orchestrator hears which tasks a new tip affects, a workspace's agent what came in, nobody of a plan's. A conflict in a plan or wave merges nothing and becomes work at once, whose merge brings the commit in: a fix wave of the plan, a task of the wave; a workspace's goes to its agent
- **A wave's open conflict**: only its own task starts until it merged. A conflict in a protected file gets no task: the wave blocks, naming the files
- **Coders and workspaces**: a coder merges at turn ends, a workspace between two steps of a turn or, resting, at once; open work is kept, conflicts with it leave markers
- **Landing of a plan**: merges a moved target in; uncommitted files of the target's checkout that it collides with make it wait

## What plans, waves and workspaces differ in

Shared code reads each difference from a field of `CentralRules` (`src/central-worktree/central.ts`); what they share is tested per kind in `src/central-worktree/kinds.test.ts`.

| Field | Plan | Wave | Workspace | Reason |
|---|---|---|---|---|
| `checkout` | worktree of its own | none | pinned pi-slot | A workspace's agent writes there and needs installed packages; of a wave only the tasks' worktrees are written. No reason recorded why a plan's is no pi-slot: a change gains nothing a user notices |
| `openWorkAtCleanUp` | refuses the clean-up | none | committed | A workspace's open work is its agent's; nothing should write a plan's worktree, so unknown work there is neither dropped nor committed |
| `syncMergesIn` | the branch | the branch | the worktree | A workspace's worktree holds uncommitted work under a running agent |
| `landsAs` | a merge commit | a merge commit | one commit with the uncommitted changes | A plan's and a wave's commits are known to others (stacked work, waves after it), so they are never rewritten; the merge commit is made also when no file differs, as whoever builds on them waits for it |
| `landingGates` | `merge_gates` | `merge_gates` | the gates of a lone task's merge | A user waits for a workspace's landing; the full run after it proves the commit |
| `rendersMap` | every target | the default branch | the default branch | A plan's target is a repository branch its owner named; the others' may be a plan's central branch, where rendered pages would conflict at every sync and the plan's own landing renders once |
| `publishesOn` (push, `hooks.after_land`) | every target | the default branch | the default branch | A plan's target is a repository branch its owner named; the others' may be a plan's central branch, which a landing never pushes or deploys |

Two differences are in no field:
- **A moved target at the landing** (`integrateTarget` in `src/task/prepare-branch.ts`): merged into a plan or wave, whose commits others know. A workspace's work is one commit by then, which is rebased
- **`factory.yaml` of a landing and what follows it**: a plan's own synced tip's, for a wave and a workspace the target's from before the landing, so an `after_land` they add first runs at the next landing. For a wave the reason is that the target's file parsed, while the one it brings in may not; none is recorded for the others

## Workspaces

An agent host (gigachad) keeps a **workspace** per thread: a central branch with its central worktree in a pinned pi-slot, set up like a lone task's: `WorkspaceView` in `src/answers.ts`.

- `open {repo, title, owner?, target?}`: `owner` an opaque handle; `target` (of `targets {repo}`) the default branch, else landings stay local: no push, `after_land`, fix task
- Synced as above by the Pi extension; `targetMoved`: others moved a branch. `sync`: the host's call at a turn boundary. Markers set state `conflict`. A changed lockfile reinstalls
- `land`: detached; `gates` repair the worktree; the stored `commitMessage`, else the `committer`'s (`scout` tier) from the diff; one gated commit at most once, `after_land`, release. A refusal (`lastLand.reason`) keeps work and message, state `open`. Uncommitted `protected` paths refuse it; edits made while it lands stay on the branch, told in `lastLand.detail`
- `land` and `release` answer `busy` and change nothing while a session's turn runs in the worktree, the caller's own included. From `landing` until the folder is freed the Pi extension ends every run that starts there; after a failed landing turns begin again
- Then `merge_gates` run on the commit (`fullRun`); a failure starts a fix task
- `review {id, brief?}`: detached; judges the diff against `base`, not the UI; `brief` is the user's intent, never proof. An approval holds until the worktree or the target changes: until then no new review starts, whatever the `brief`
- `commitMessage {id, message}`: what the user agreed to, landed as is. Refused while landing and once ended
- `rename`: `git branch -m`
- `release`: commits open work, frees the slot; the branch stays until the target has its commits
- `actions` of its view: what its state accepts now, by the one check every step throws (`workspaceRefusal` in `src/workspace/workspaces.ts`)
- Only a landing or `release` ends it, never its age
- `tasks.wait {workspaces}` waits for a land or review; it, `get` and `list` resume an interrupted one
- Board: `workspaces` of `waves.list` (`VIEWS.md`)

## The supervisor's loop

1. Declare the whole plan: approve its brainstorm plan record (one wave per specification), else `waves.start` per wave with `after`; settle shared interfaces in contracts. A goal that builds on another, also of another plan, links to it; its plan can be approved right away
2. Wait: notices arrive in Pi, else `tasks.wait`; decide from the view's `next:` line: answer, correct, retry after fixing the cause, or cancel
3. At landing read the plan's card, `plans.report`

## Plan messages

How supervisors, architects and the planner tell each other what concerns another plan (`messages.send`, `messages.list`).

- **Who sends**: a supervisor (`send`, `list`), an architect (`send` only), the planner (`planner` below). The sender is taken from the caller, never from a parameter
- **To whom** (`to`):
  - `planner`: always the planner; a plan of that name is addressed by its record id
  - a plan's name or record id: the message reaches the one session that supervises that plan at delivery, the first of its `sessions`. A name that several live plans have is refused, naming their ids
  - an architect is no recipient: an answer to it goes to its plan's supervisor
- **Refused**: a landed or cancelled plan, a plan no session supervises, a supervisor writing to a plan it supervises
- **Answering**: to the plan the notice shows as sender, or `planner`; a supervisor that supervises no plan in the repository cannot be answered
- **Delivery**: once, in the order sent per recipient, as a notice to that session alone, also when it is closed and across restarts. Nobody else is told, the owner neither
- **Planner**: its messages wait in the store until a planner run takes them; a message starts no run
- **Binds nobody**: it changes no plan, wave or link. An agreement counts only once it is in the graph, a specification or a contract
- **Not `intercom`**: genai-host's tool stays for messages between sessions; a plan message addresses a plan or the planner

## Explaining findings

Agents report findings with `report_finding`; an explainer checks each critical or high one in the code, rates it and explains it, or closes it with a reason. One detached job per repository does so, one run at a time; no `factory.yaml` or registration is needed.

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
| `hooks.after_merge` | run in the primary checkout after a lockfile-changing merge |
| `hooks.after_land` | once per landing of a plan, a lone task, or a wave or workspace on the default branch, detached, in the primary checkout; env `FACTORY_REPO`, `FACTORY_BRANCH`, `FACTORY_COMMIT`, `FACTORY_PLAN`. Its end and a refused push are a notice to the declaring session, for a workspace the `thread` stored by `workspaces.changelog`; without one nobody is told |
| `gates` | fast checks (types, lint): after every coder turn of a wave's task and every task's merge |
| `task_gates` | extra commands at every task's merge, after `gates` |
| `gates_at_task_merge` | `false`: a wave task's or workspace's merge runs `task_gates` only (default `true`) |
| `merge_batch` | How many merges waiting for the same target, with the same gates, share one gate run at most (default `1`: each runs its own). A failed batch falls back to a run each |
| `merge_gates` | every check and suite: once per wave, after its review approved (default: `gates`) |
| `protected` | globs the coder must not touch (default `.factory/**`) |
| `push` | push a landed target upstream, on the same landings as `after_land` (default `true`) |
| `render_map` | landings commit the rendered map, a wave's and a workspace's only on the default branch (default `true`) |
| `changelog` | landings add to `CHANGELOG.md` (default `false`) |
| `categories_findings` | what agents may report as a finding, name to one sentence; replaces the defaults `security`, `data-loss`, `performance`, `friction`. A role file's `categories_findings_additional` adds to either; a name in both fails the agent's launch |
| `review_preview`, `preview` | the app the final review checks live if a `user_visible` path changed (`start`, `stop`: argv; `user_visible`: globs; `ready_timeout_s`, default 300), run in a pi-slot borrowed at the reviewed commit; clients only |
| `app_slots` | argv of the pool running the `preview.apps` that coder, reviewer and orchestrator claim with the `app` tool, run in the main checkout; agents see name and `description` (`src/pool/app-claims.ts`) |
| `settings` | repo settings (`maxRounds`, `models`, `roles`, ...) under start overrides |

Other keys are refused by name. A gate step exits 0 to pass, 75 for a broken environment, else fails; a failed step reruns once (then `flaky`), unless its last output line, the trailer `gate-reruns: {"flaky": [...], "reran": [...]}`, names what it reran itself. Task gate runs get `FACTORY_BASE` and `FACTORY_CHANGED` (a file of the changed paths; both or neither), a wave task's merge also `FACTORY_OWN_TESTS=1` (only the changed test files); other gate runs run the whole suite.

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
  - Without the key: the service that already runs at the default place (`<agent dir>/harness-bridge`, gigachad's) is used, never started or replaced
  - With it: `engine: {agentDir?, stateDir?, piCommand?}`, `connectPi`'s defaults for what is left out; the service of those places is started detached when none runs
- The target branch needs a committed `factory.yaml` (`/factory init` drafts one)

## Agents are engine threads

Every coder, documenter, reviewer, orchestrator, architect, planner, scout, explainer and committer is a thread of the Pi engine. Compared with your own Pi in a terminal, such a thread has:

- the factory's composed system prompt, not Pi's default one, and no place file, chat extensions, user skills or `AGENTS.md` of yours
- the extensions and tools of `agents.yaml` and its role; of the `builtin:` extensions only codemode, so no `tool_search`
- a `factory` tool answer above 20 KB with its middle removed and the full text in a file the result names
- as a reviewer, a fresh thread for every review, with earlier verdicts as text
- in every role but the committer and the explainer the tool `report_finding`: what the agent noticed goes, with its task, wave, plan and commit, to the repository's exploration `<repository>/explorations/reported`. Its categories are those of the launch (`categories_findings`)

A task or wave that ran on a Pi process goes on in a new thread, whose first message holds its request or brief and then the message at hand.

**Back to a release with Pi processes** (`cd packages/agent-factory`):

- `bun src/release.ts rollback <repo>` while that release is still `previous`, i.e. one promotion lies between
- `rollback` is a stopgap: the next factory landing on master that changes this package, or a catch-up with another host's, promotes master's thread release again, and any second promotion replaces `previous`
- Lasting, and the only way once `previous` is another release: land a revert on master (it may conflict with later work); that landing promotes it, with no promote by hand
- No command goes further back than `previous`: `promote` only moves forward. An older release's 30 days installed (`RELEASE_KEPT_MS`, longer while in use) only keep its processes and waves running

## Where state lives

`<agent dir>` is `PI_CODING_AGENT_DIR` (default `~/.pi/agent`), `<home>` `<agent dir>/factory/`, `<root>` `MEMORY_STORE_ROOT` (default `~/.pi/memory_store`).

| Where | What |
|---|---|
| `<home>/tasks/` | per task record, log, lock, inbox; `<id>.start`: its start command, written before the record (older records hold it inline as `start`, still read); `<id>.changed`: empty marker, rewritten after each new state, question, block, note, result, timeout or handoff in the task's log, never for transcript content |
| `<home>/tasks/index/records.jsonl` | cache of the origin, wave and repository of each task record; a supervisor's look and `waves.list {origin}` choose the records they read by it and add the missing ones. Lines of removed tasks stay and are ignored |
| `<home>/waves/` | per wave a link to its home, lock, log; `<id>.changed`: empty marker, rewritten after each event of its log |
| `<home>/waves/index/origins.jsonl` | cache of the session that declared each wave; a session's lookup of its waves adds the missing ones by itself. Lines of removed waves stay and are ignored |
| `<home>/waves/index/ended.jsonl` | cache of the repository, plan and merge commit of each ended wave, by which a commit is recognised as a wave's merge or a plan's landing; the lookup (`waveMerges`) adds the missing ones. Lines of removed waves stay and are ignored |
| `<home>/cache/brainstorm-waves/<wave id>.json` | cache of what `brainstorm.get` takes from an ended wave, computed again when the wave's log changes or a task of it is removed; safe to delete |
| `<home>/architects/` | per plan store (URI-encoded) a folder with the architect's log, turns and lock; `<store>.changed`: empty marker, rewritten after each event of that log |
| `<home>/planner/` | per primary checkout (URI-encoded) a folder with the log of its planner's runs, each run's brief and session, and the lock |
| `<home>/workspaces/` | per workspace its record |
| `<home>/messages/<url-encoded primary checkout>.jsonl` | a repository's plan messages, append-only. Delivery is not stored there: it is the claim of `message:<id>` in `notified.jsonl` |
| `<home>/explainers/<repo>/` | per repository's explainer its lock, log, `checkout` (the primary checkout) and `queue.json` (the run in progress, batching, cooldown, what a clean-up missed) |
| `<home>/threads/<session>.json`, `supervisors/<session>.json` | a thread; a bound supervisor |
| `<home>/tool-server/` | the tool server's state |
| `<home>/agents/<caller>.jsonl` | per agent launch, per task, wave, workspace, plan store or session |
| `<home>/agents.yaml` | per-machine `agents` override |
| `<home>/core-budget/` | the core budget's bookings, held and waiting, and the recorded sizes of commands |
| `<home>/run-facts/` | what runs recorded for the statistics: launches, spans, gates, provider events; `machine/` the machine facts (below) |
| `<home>/repos/`, `releases/` | registered repositories; releases (`current`, previous; `users/<commit>/<pid>` marks a process that loaded the plugin from one) |
| `<root>/<repo>/` (map store) | its map; per plan `owner-notes.md` (appended once per wave at landing) and `run/` (`plan.jsonl`, `plan.fold`, `contract/`, `report.md`) |
| `<root>/<repo>/<plan>/run/waves/<tag>/<id 8>/` | a wave's home: `wave.jsonl`, `.fold`, `orchestrator/`, `reviews/`, `sessions/` |
| repository git dir | `factory-merge.lock` (a branch's move), `factory-after-merge.pid` (the `after_merge` hooks; `factory-after-merge.owed` until they passed), `factory-merge-pool/targets/<url-encoded branch>/` (a merge queue per target branch; `batch.json` in it: what its last batch passed or failed); refs `refs/factory/...` |
| `<repo>/../worktrees/<repo>/` | worktrees of pi-slots (`slot-<n>`) and reading folders (`read-<n>`), gate proofs, plans' central worktrees |

**Machine facts** (`<home>/run-facts/machine/`, written and read only by `src/base/run-facts.ts`):
- `waves/<wave>.jsonl`, `unscoped.jsonl`: per measured command its use, core booking, CPU, memory and processes; per agent launch readings of the same figures
- `samples/<UTC day>.jsonl`: samples of the machine: time stalled for a core or memory, available memory, agents and heavy commands running
- A figure that could not be measured is null, never 0

**Statistics**: `insights {wave?, from?, to?}` answers from them:
- `machine`, per machine in the window `from`/`to` (default: the wave's time, else the last 7 days): usage per command, role, task and wave, stalled shares, pressure over time, the sampler's own CPU
  - A gate step that ran only a change's own tests is a command of its own, `FACTORY_OWN_TESTS=1 <command>`, here and in the plan report
- `summary`, over all waves only: what stands out in the last 7 days against the 28 before, in words, by the fixed rules of `src/stats/insights-summary.ts`; it states comparisons, never causes
- `taskTimes`, per task of the scope: time queued, in the model, tools, tests and review, its rounds, CPU time and cost of the discarded ones

`defaults.yaml`'s `agents` sets the extensions every agent's Pi loads and per role the extension tools, hidden tools and prompt fragments; `<home>/agents.yaml` replaces each key it sets whole.

Role files `roles/<role>.role.md` hold a reading role's fixed prompt and built-in tools. A role's tools are changed in its row of `ROLES` (`src/agents/agent-roles.ts`), its answer format in the TypeScript schema beside the code that takes the answer. What a thread starts with: `src/agents/thread-agent.ts`.

The **tool server** (one per machine, on demand) serves a run's token only its granted tools, each call in a child `src/agent-call.ts`. Orchestrator and coder threads resume across turns; others end revoked.

**Coder threads**:
- `roles/coder.role.md` holds the coder's and documenter's built-in tools (no prompt); `harnesses` in `agents.yaml` (tier → harness; the Pi engine serves `pi-bare` only)
- The task runner steers the thread through harness-bridge run hooks: a write outside the worktree is denied, between steps it syncs the target and tells the output limits' report or stop, at a run end it runs the round's pipeline
- `ask` and `note` go to the task's outbox, drained at each run end; an ask ends the turn and rests the task until answered
- `<dir>/thread.json` maps a task's session to its engine threads; views and cost read them through harness-bridge (`src/agents/thread-transcript.ts`)

**Thread supervisor**: a gigachad thread can supervise over MCP, through CLI-only actions its genai-host calls as `factory <action> '<json>' --call`:
- `grants.issue {role: "supervisor", tools}` answers an unbound grant (`mcpServer` url and header); needs a reachable engine
- `grants.bind {grant, session, engineSession?}` binds it once (`<home>/supervisors/<session>.json`; engine calls: `engineSession`); a tool server restart loses unbound grants: issue anew
- `grants.revoke {session}` drops the session's tokens and binding (`{grant}`: an unbound grant)
- A second kit server (`supervisor-port`) serves `factory` and `brainstorm` as the Pi supervisor's; `brainstorm.open` comes first
- Notices (`src/actions/thread-supervisors.ts`): one injected context per look, briefs whole, its transcript line at most 500 characters; it starts a turn only for a notice that needs an answer or is marked to start one (needs the harness's `idleContext`)

**Engine session without a binding** (a coding thread that started factory work):
- Its own Pi process delivers its notices while it runs, as in a terminal
- While work it started is open, that process keeps a record `<home>/engine-sessions/<session>.json`. Once the process is gone (idle close, service restart) the tool server delivers through the engine, as injected context, until the session has a process again or nothing is open. For a session without a record and a binding that has a [plan message](#plan-messages) due, the tool server writes one that names no process
