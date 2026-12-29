# Views

Every event of the factory (an action's result, a notice) has one view model, its **card** (`src/views/cards.ts`), built
from the state. Three forms come from it:

- **Full view**: the action's JSON result, stable and complete, for programs: `callAction`, `factory <action> --json`,
  the `result` in a tool's `details`. Every action's parameters: `factory actions <name>`
- **Agent's text**: the card as text (`cardText`), for a model's context: the `factory` tool in Pi, the
  CLI without `--json`, the text of a notice
  (an informational notice's text is the card's one line, `cardLine`; a merged wave's also holds its summary)
- **Card**: for people. A surface (Pi's TUI, gigachad-bot) renders the card and never parses the
  agent's text

## The agent's text

- First line: the title, the short id (8 characters; every action accepts it), the state, progress, tag, cost in
  dollars (formatted by `dollars`, `?` when unknown). Then one `label: text` line per row, one line per finding, the text, and last `next:` with the actions
  valid now
- Only what the next decision needs in that state: a question, a failure with its output's tail, the findings, the
  merged commit. Never a path (a home reads `~`), a timestamp or a session id
- An error is one line with its way out: `refused: wave 3f2a91c0 is merged, nothing can be added · next: waves.get`
- `tasks.list` and `waves.list` show what is not finished, then a count of the rest. `tasks.timeline` has no agent's
  text: it is not in the agent's tools, the CLI prints JSON

A task that asks, as a notice in its origin session (`factory: ` before the card's text; an informational notice is only the card's one line, `cardLine`):

```
factory: a coder asks  id 4ae7325b  waiting_answer  factory/w1  $2.10
  task: feat(waves): declare a wave
  round: 1
waves.start takes overrides the tasks inherit, but the declaration has no field for them. Add one?
  next: tasks.message (answers it), tasks.cancel
```

A wave, as `waves.get` answers it:

```
wave factory/w1  id 3f2a91c0  blocked   1/3 done  $18.40
  wave: the wave mechanism
  tasks: record done (record00), actions running (actions0), docs pending (docs0000)
  review: 2: rejected
  high  src/wave/wave-runner.ts:309  A wave whose tasks can never start stays building forever.
  next: waves.add, waves.cancel
```

A merged wave with a plan shows no findings but two rows: `minors` (the points its minors tasks fixed and left; 0 for a wave without one) and `open points` (of the wave, in the plan).

A wave blocked by a failed suite (`gates`) shows the suite's output tail.

Wave actions (`waves.get`, `waves.table`, `waves.retry`, `waves.cancel`, `waves.list {id}`, …) take the wave's `id`, a unique prefix, or its tag (the newest wave with it not cancelled).

**A wave's notice** is leaner than `waves.get` (`waveNoticeCard`): one `status` row (its tasks counted by state, `done 2 · running 1 · pending 3`), only the tasks that changed since the wave's last notice (the first notice: every started task), its scouts as `id state`, and the facts of its stage (why, review, failed gate, merge). The whole view stays with `waves.get`.

**A blocked task's notice** (`taskNoticeCard`) shows the failed gate step and the output from its first error line on, at most 10 lines. Its `log` row names the task's Pi session file: its factory-gate entry holds the failing command, exit code and the last 4000 characters of output (no separate gate log file). Blocked-task notices with the same cause (same failed gate step and first error line) are held while `BLOCK_GROUP_WINDOW_MS` is open and another task of the repository still runs; they then arrive as one notice naming every such task with its log (`blockedTasksCard`), each task delivered once (`notified.jsonl`).

A `tasks.message` to a wave's task that has not started answers `queued`: it waits in the coder's [pool](.docs/planning.md#a-coders-messages) and is given at the task's start.

A wave that names specifications (`specifications` of `waves.start`, `waves.update`) shows them in the row `specifications`, on every card of the wave. Grouping by specification is `plans.get` and `plans.report`; a timeline keeps its order.

The orchestrator's question is a notice beside the pool message that asks it: its title names `the factory's intercom or waves.message`, its row `next` only `waves.message`, by which the app offers to answer; a contract change that its orchestrator will not read because the wave reviews, merges or waits for approval is a notice. A coder's question that the orchestrator's turns left open is noted to the supervisor, naming the task. The question and `plan_failed` carry the wave's state.

An orchestrating wave without a task that waits on its orchestrator's question (one without a default) is not interrupted: its card's `why` row says it waits for the supervisor's answer, and the question is the same notice.

A wave without an origin has the row `origin`: a plan's wave reports to the supervisor sessions of its repository, any other to nobody. A landing stop that declared a fix wave answers `plans.finish` with a quiet card `plan <name> waits for its fix wave <tag>` (rows `fix wave`, `commit`); the supervisor hears of the stop only through that wave's notices.

A merged wave's notice starts no turn. With the summary its orchestrator wrote for the user it holds the head line, at most one line of facts, the summary verbatim (`summaryNotice`: no path or id replaced) and the line with `details:`, and is never folded for a session that comes back later; without one it is one line. A plan wave's milestone-ending merge does not wake the supervisor, a plan-less milestone's merge does, without listing the milestone's waves. A wave's card lists its own tasks, each with its commit once merged. The landing of a plan wakes it with the plan card.

`plans.report`'s card has a row `map` when the plan's map-use log has lines: the overviews delivered and how many were current, the directories cited in decisions, the confirms, replacements and refused writes, and per wave its orchestrator's reads before its first task. A scout's card lists in `written` the directories whose overview it wrote, until its report arrives.

A [pool message](.docs/planning.md#messages) to a supervisor is a notice of its own:

- The agent reads it whole, as the pools word it: kind, id, sender, pool, text, `data`, and for a question the default and how to `reply`
- Its card is of kind `action`, `quiet`: the title is one line naming kind, sender and the text's start; the text is the message
- It starts a turn, one per message, never folded with others; as `tasks.wait` judges it, it needs no answer
- What a planner run changed reaches each changed plan's supervisor as one such message from the planner

The planner's notice goes to the session that started the run, once per ended run; its card is of kind `plan`:

- Title: the planner of the repository is done, failed or was interrupted
- Text: the summary, the proposals and the goal conflicts, with the line that conflicts are the owner's to decide; after a failure the error; after an interruption that the changed plans may not have been told. Its details line names `planner.get`
- A run that failed, was interrupted or found goal conflicts is `attention` and needs an answer; any other is `quiet`

The architect's notice goes to the session that caused its turn: a turn that ended `done` is quiet, one row per specification with the contracts it provides and consumes; a turn that `failed` or was `interrupted` is an attention notice with the error and a `next` row naming a write of the plan record or a specification to retry.

## The card

```ts
interface FactoryCard {
  v: 1;                          // a renderer ignores fields it does not know
  kind: "wave" | "task" | "scout" | "proof" | "contract" | "decision" | "action" | "plan";
  tone: "attention" | "quiet";
  title: string;                 // one line, no "factory:" prefix
  tag?: string; id?: string;     // the wave's tag; the short id
  state?: string;
  cost?: number;                 // cents
  progress?: { done: number; total: number };
  rows?: { label: string; text: string }[];   // the row "next": the actions valid now
  findings?: { severity: "critical" | "high" | "medium"; file?: string; line?: number; text: string }[];
  text?: string;                 // markdown: a question, a message sent, a report; failures fenced
  answers?: string;              // decision: the notice key it settles
  tasks?: CardTask[];            // wave card: its own tasks only
  landing?: CardCommit & { target: string };   // plan card
  time?: number;                 // plan card: ms
  specifications?: CardSpecification[];        // plan card
  minors?: { fixed: number; open: number };    // plan card
  summary?: string               // merged wave's card: Markdown for the user, every view shows it whole and unfolded
    | CardSection[];             // plan card: non-empty sections in order
}
type CardCommit = { sha: string; subject: string };                      // sha: 8 chars
type CardTask = { key: string; title: string; state: string; commit?: CardCommit };  // commit: its merged commit
type CardSpecification = {
  id: string; title: string;     // the specification's
  cost?: number;                 // dollars, unrounded (the card's cost is cents); absent while unknown
  repo?: string;                 // the repository's directory name
  tasks?: CardTask[];            // of the merged waves serving it
  landed?: CardCommit[];         // the merge commit of each serving wave that landed several
};
type CardSection = { title: string; items: string[] };
```

No field is undefined and no list empty: a card survives JSON unchanged. A notice carries `details {key, card}`, a
`factory` tool result `details {result, card}` (none on an error).

- **Kinds**: `task`, `wave`, `scout`, `proof` (a gate proof), `contract` (a contract change that reached done
  tasks, or for an orchestrated wave one its orchestrator will not read because the wave reviews, merges or waits for approval: per changed part a row `added`, `changed` or `removed` with its path and heading, its `old` and `new`
  text, then the done tasks; a change that only adds reaches no done task and makes no card; a started task's
  follow-up holds the same parts),
  `decision` (a supervisor's action that settles something: `answers` names the notice it settles, read from state
  when the action runs; logged per origin, `decisions.list`), `action` (any other result: lists, settings, models)
- **Plan card** (`plan`, quiet): the landing note of a plan, built by `planCard` (`src/views/plan-card.ts`), lean: the details are `plans.report`. Head: title, `landing` (target, commit, subject), cost, `time`. Rows are counts only, for the waves this landing covers first (a later landing never repeats an earlier one's): `deviations`, `decisions` (distinct), `open points`, `owner notes` (the new entries and the path of the plan's `owner-notes.md`), and `details` naming `plans.report <store>`. Its agent text is the card's rows. No wave ids, task ids or sibling lists
- **Tones**: `attention` for what needs a ruling (a question, blocked, interrupted,
  tasks that can never start, failing gates); everything else, a merged wave included, is `quiet`

## The wave table

One row per agent of a wave, read on demand with `waves.table` by the supervisor, the orchestrator (always its own wave, whatever `wave` it passes) and the reviewer (a factory pi only). No brief, notice or listing holds it.

- Kept in the wave's `kept` event when it ends, or later by its runner while a thread's transcript is out of reach; without that event it is computed on read
- Row: agent, tier, model, wall time, cost; output and input tokens by kind; per tool calls and tokens; failed calls, `probes`, turns, peak context, `waitingMs`
- `probes`: failed calls that only probed (`isProbe`, `src/agents/session-figures.ts`: a bash command exiting 1 with no output, an `ls`/`cat` of a missing path, a read of a missing file), counted apart from `failed_calls`; `plans.report`'s tool-failure summary does the same. A Pi timeout still counts as a failure
- `waitingMs`: time waiting on another party (a question it asked, a scout's report), never on the model
- Role figures: coder (output before its first change, lines changed, lines per 1,000 output tokens, rounds with their trigger), orchestrator (cost before the first task, tasks cut, longest chain, relays that changed or only acknowledged), reviewer (findings, verdicts, tokens per review, findings that led to a change), scout (tokens per report)
- Also sums by role and the flow: coders running and free, the longest `after` chain by state, idle time
- Estimated (characters per token): tool-argument tokens and per-tool tokens; unknown is `null`

## Pi

Notices (`factory-notice`) and the `factory` tool's calls and results are drawn as cards (`src/pi/cards-tui.ts`):
icon `◆`, title (toned when it needs a ruling), tag, state, cost, progress, rows, findings by severity (collapsed to
counts), text; a merged wave's summary is whole also on a collapsed card. Lists of conventional titles (a card's `tasks`, a specification's `tasks` and `landed`, the specifications, the `landing` subject) are drawn in two aligned columns: the `type(scope)` prefix (muted, padded to the widest of the list), then the text. Readable is the default; **Alt+V** toggles every factory card of the session to the agent's text. In
a session that declared waves, a widget above the editor (`src/views/session-widget.ts`) draws the tree and the agents table.
The tree is the widget's alone: its input (`treeInput` in `src/views/tree-input.ts`) comes with `notices.pending`. The agents
table is also a part of `waves.list {origin}`, from the part of that input with the agents and their runs (`runsInput`). One
view model (`src/views/view-rows.ts`) builds both, so for one session and one disk state the widget and the listing show the
same agents and cost.

**Grid**
- One grid for the header line and every tree row, two spaces between cells, in this order:
  `tree marks | time | context | tier | type | name | prefix | description | cost | status`
- Tree marks: tree lines, `▾`/`▸` on a row with rows, then the mark (working: spinner, `✓` done, `✗` cancelled, `!` attention, `?` question, `○` waiting)
- A row with a count (`3/7 tasks`, a plan's `2/4 specifications`) shows it over context and tier together; other rows show context (`<n>k`) and tier
- Type: the agent's role, or `plan`, `wave`
- Prefix: the conventional `type(scope)` prefix of a wave's or task's title, muted, padded to the widest drawn; the description holds the text after it. Absent when no row has one
- Name: cut at the 90th percentile of the names drawn, with `…`; the full name is in the row's detail
- Description: text, a row in `Now`'s step (what moves it: its active agents, running task keys, or why it waits), time of day, facts (a wave's specifications, `stacked on <tags>`; a task's `stacked on <keys>`, work started on reviewed changes that have not merged yet, it merges after them; a task's state only when it needs the supervisor), joined by ` · `; a plan's map numbers (`map <n> delivered, … refused`); cut first when the canvas is narrow, cost and status stay whole
- Header: `Factory`, `<k> cards to rule on`, then `header.perTask` (contract `metrics`) over the done tasks of the newest ≤10 ended plans of the tree (its `window` `{kind: "plans", n: 10}`): `last <plans> plans`, `<tasks> tasks`, `<$>/task` (`cost`, mean of the done tasks' own cost), `all-in <$>/task` (`allInCost`, the plans' whole cost, orchestrators, reviewers, scouts and architects included, ÷ their done tasks), `<t>/task` (`time`, mean of the done tasks' own time), `throughput <t>/task` (`throughput`, Σ plan duration ÷ Σ done tasks), drawn only when one of these numbers is known; durations read `<x>min <y>s` (`48s` under a minute), the session's total cost (`header.cost`), `<n> active` (agents at work); no time, count or type. A cost or time that is unknown reads `?`
- With an origin `header.cost` covers the session's whole history whatever the listing window: its listed waves, its ended waves outside the listing by their kept record (computed from their session files when it is missing), every plan of those waves' stores and the plans whose architect it gave a turn, its agents and tasks outside waves. Narrowing by id, plan, tag or repo narrows it too. `agents.totals` sums the same runs, so its costs add up to `header.cost`; the part `cost` of `waves.list` is the same figure
- In the `waves.list` view data `workspaces` is the `WorkspaceView` of those workspaces (`[]` when none), the same list the tree's rows are built from; each `workspaces.*` action answers its own card
- `waves.list {parts}` answers and computes only the parts named: keys of the full answer, or the short `waveRows`, `activeAgents` and `cost`; for a client that reads it again on every notice
- In the `waves.list` view data `unknown` lists `{kind, id, why}` for each agent whose usage or ended wave whose kept record is unknown, left out of every number above, and each wave this release cannot read, left out of the answer; empty when all is known. The tree holds the same list for the widget
- In the `waves.list` view data the top-level `brainstorm` is `null` outside a factory session, else `{repo, store, logs, graph, work}` (each log `{seq, items}`; `work` `{nodes}`, the work graph; `graph` `{nodes, roots}`, the relation graph over records, waves, tasks and their agents (a plan's waves come from its factory plans: `factory_plans`, written by the plan's approval, any repository) (kind `agent`, with launch, cache share and cost/tokens), each node with `status` and `needsOwner`, roots with `needsOwnerCount`; as `brainstorm.get` answers); the widget builds its rows of kind `brainstorm` and `brainstorm-item` from the same records. Details: `run/views.md` of the plan store
- A view that shows ended plans closed reads `brainstorm.get {foldEnded: true}`: without what hangs under ended plans, whose closed rows `settledPlans` gives. `brainstorm.details {plans}` answers what was left out; a plan's `key` changes whenever its part does

**Rows**
- Groups: after the header and `Agents`, one section line each, `Now`, `Plans`, `History`, with its row count; a click opens or closes it (the depth click acts on them like on rows). `Now` and `Plans` are open by default, `History` closed. `Now` without rows reads `idle`; `Plans` and `History` without rows are not drawn. The widget stays hidden while the groups, the agents and the rulings are all empty
- Row ids start with their group (`now/`, `plans/`, `history/`): a running wave stands in `Now` and under its plan, each place toggles on its own
- `Now`: work at it or waiting for a ruling, what needs the supervisor first, then oldest first
  - Every wave neither final nor queued, with its orchestrator, reviewer, why, unfinished tasks, scouts and the closed `Finished` row
  - Tasks outside a wave that are neither done nor cancelled
  - Workspaces (contract `workspaces`) that hold a central worktree, of the listing's repository (every repository's when it has none), the same list `waves.list` answers as `workspaces`: row kind `workspace`, name `workspace`, prefix and description from its title, fact its branch, cost its own (`cost`; not in the session's runs or `header.cost`), status its state, no children. Mark: `attention` (needs a ruling) in state `conflict` or after a refused land (`lastLand.ok` false; it stays until the next land overwrites `lastLand`, a sync alone does not clear it), `working` while `landing` or `reviewing`, else `waiting`. A released or landed one is no row
  - A plan's architect while its turn runs or when its latest turn failed or was interrupted; scouts queued, running or interrupted
- `Plans`: the brainstorm row first (closed), then one row per open plan (a wave not final or a plan agent active), same order as `Now`
  - A plan is its brainstorm plan: the stores its plan records claim in `factory_plans`, read in the brainstorm of each store's `brainstormRepo`; a store claimed under several plan names belongs to the first record claiming it. Key `<brainstorm repo's basename>/<plan_name>` (row id `plan:<key>`), so one plan spans repositories and same-named plans of two brainstorms stay apart. A store no plan record claims is a plan of its own, named `planNameOf(store)`. Row: type `plan`, name its `plan_name`, description its repositories, count `done/total specifications` (those served by a merged wave), cost of the session's runs of its stores (its waves and plan agents; equal to the brainstorm graph's plan node and to the sum of `plans.report` over its stores when all its waves are the session's), time from its first wave's declaration to its last wave's end (running while open), map numbers
  - Its rows: its architect and plan scouts (working while a turn runs, attention when the latest turn failed or was interrupted, else done), then its waves serving specifications oldest first, then its other waves
  - A wave without a plan stands as a wave row of its own
- `History`: closed rows, newest first by end: ended plans (every wave final, no plan agent active), ended waves without a plan, tasks outside a wave that are done or cancelled (by when they started)
- A wave row: name the repository's basename, prefix and description from its title, facts (`after …`: a queued wave's upstream waves, also of other plans; `stacked on …`, slot wait, rejections), status the stage, count of tasks. An ended wave outside the listing is a row from its fold, without children
- A wave's rows: orchestrator, `reviewer`, then unfinished tasks; scouts under their tasks; finished tasks under one closed `Finished` row (`<y> tasks`, count of tasks) per wave
- Map numbers: the plan's pages delivered, current and cited, confirms, replacements and refused writes, summed over its stores from `run/map-report.json`; shown only when a store has the file
- The brainstorm: in a factory session (marked by `brainstorm.open`) the first row of `Plans` is `brainstorm`, closed; a click opens it: records nested by their `from`: plans with their specifications, each specification's ideas, each idea's questions and decisions; then ideas in no specification, then loose questions and decisions. An item with several parents shows under each place. Row ids are paths (`plans/brainstorm/plan-1/specification-2/idea-3/question-4`), so each place toggles on its own. A question's status is open or answered; an idea shows its open count. Other sessions show none

**Agents section**
- Right under the header: `Agents`, `<n> agents · <window>` (`<n>` is `agents.rows.length`; the window `last <duration of RECENT_WAVES_MS, 24 hours>`, `all time` with `all: true`), closed by default; drawn when `<n>` is not 0
- `agents.rows`, oldest first: every agent of the listed waves, plus each plan agent (architect, plan scout) and each agent of the session outside a wave (task agent, task or session scout) that is active or started within `agents.window`; with `all: true` every one of them
- Open: a head, one line per row, a foot line per type (`agents.foot`) that sums exactly those rows (count, cost, time)
- `agents.totals` is the all-time count, cost and time per type over the session's runs (the runs `header.cost` sums); `waves.list` answers it in its part `agents`, the widget draws only the foot
- Columns: started, time, type, tier, wave, cost, context, cache, status
- A click on a column name sorts by it; again flips ▲/▼; the foot is never sorted

**Mouse** (fullscreen mode only; Pi routes none otherwise)
- Click on a row with rows opens or closes it; on a row with a detail opens it; on the header cycles the depth (default, all, none; `/factory waves` is the keyboard path); on `Agents` opens or closes it
- Drag the header line to set the widget's height; the wheel scrolls the lines below the header

**Details** (`src/views/task-detail.ts`, window `src/pi/task-detail-tui.ts`)
- `/factory show <task id> | orchestrator [wave id] | reviewer <wave id> | architect <plan store>`, or a click on the row
- Task: brief, final message, then what was said to and by the coder in order (messages, questions, turn ends, failed gates, a wave reviewer's rejections); its facts line starts with the full name when opened from a row
- Orchestrator: contracts, tasks and questions with answers it wrote
- Reviewer: wave reviews with findings and UI checks (result, the screenshot path of a failed one)
- Architect: its turns with state and error, the last done turn's decisions with reasons and per specification the contracts it provides and consumes
- j and k scroll, h and l step through the rows of the widget that have a detail, Esc closes
