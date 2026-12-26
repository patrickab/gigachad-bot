# `packages/agent-factory/src/views/cards.ts`

Builds the cards of tasks, waves and other factory events, and the text and notices an agent reads from them.

A card is the structured summary of a task, wave, scout, workspace, gate proof, release or decision. Building it here once means the terminal and the chat bot only render it, and the agent reads the same content as text. Notices to the supervising session are made here too, cut to what it needs to act on.

Consumes:
- The views of tasks, waves, scouts, workspaces, proofs and promotions as the factory answers them, a wave's list of tasks that can never start and a workspace's accepted actions among them
- The card model of the base layer, and the text scrubbing for agents

Provides:
- Cards for all surfaces, complete: a surface computes nothing itself
- The agent's text of a card, scrubbed, without what the agent itself just sent; the files of its log and report rows keep their uuids whole
- Notices: the full text and card for the transcript, a brief of about three lines for the agent's context
- The row helper and rate precision that the insights card in stats/ shares

Invariants:
- Pure: no I/O and no import of Pi
- A card that cannot be built becomes a quiet card with the fallback title, never a failure: the action already happened
- Tone `attention` only for what needs a ruling
- A card has no undefined field and no empty list, so it survives a JSON round trip unchanged
- Which actions a workspace's state accepts comes from the view's `actions`; the card only adds guidance, and leaves out what that guidance names or what does nothing

Facts:
- A card's cost is in cents while every other cost is in dollars: convert at the boundary
- Row labels are a contract: the brief, the one-line notice, the details pointer and the agent text's kept paths pick rows by label (`why`, `interrupted tasks`, `gates failed`, `failing`, `error`, `log`, `report`, `open points`, `plan`, `next`), so renaming a label silently drops it
- A blocked task's notice puts its log row before the last row, relying on `next` being last
- The first two lines of a failure excerpt are the failure's cause: the notifier groups blocked tasks by them
- A brief with `withText` keeps a question whole and so can exceed three lines
- A wave card shows the tasks that can never start only while the wave is in stage building
- A landed or released workspace still accepts `workspaces.release`, which its card leaves out because it does nothing there
- The card of the `insights` answer is not here: `stats/insights-card.ts` builds it

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](agent-view.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](../actions/actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-insights.ts`](../actions/actions-insights.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-release.ts`](../actions/actions-release.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](../actions/scout-tool.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`notice`](#interface-notice) | function | ×6 | ×19 | The notice `key` to `origin` of the card `build` makes; a card that cannot be built is a quiet one titled `title`. | `packages/agent-factory/src/views/cards.ts:1072-1075` |
| [`lineNotice`](#interface-lineNotice) | function | ×4 | ×9 | `notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`. | `packages/agent-factory/src/views/cards.ts:1078-1082` |
| [`decision`](#interface-decision) | function | ×3 | ×13 | A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given)… | `packages/agent-factory/src/views/cards.ts:918-921` |
| [`fenced`](#interface-fenced) | function | ×2 | ×3 | `text` as a fenced block (output, logs): code, never markdown. | `packages/agent-factory/src/views/cards.ts:65-68` |
| [`present`](#interface-present) | function | ×2 | ×2 | The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of… | `packages/agent-factory/src/views/cards.ts:995-1005` |
| [`proofCard`](#interface-proofCard) | function | ×2 | ×3 | A gate proof: id, state, branch and commit, each step; the failing step's tail as text. | `packages/agent-factory/src/views/cards.ts:413-428` |
| [`scoutCard`](#interface-scoutCard) | function | ×2 | ×4 |  | `packages/agent-factory/src/views/cards.ts:330-344` |
| [`scoutEndTitle`](#interface-scoutEndTitle) | function | ×2 | ×2 | `scout &lt;id> reported`, or how it ended. | `packages/agent-factory/src/views/cards.ts:326-328` |
| [`taskCard`](#interface-taskCard) | function | ×2 | ×8 |  | `packages/agent-factory/src/views/cards.ts:105-131` |
| [`unreachableTasks`](#interface-unreachableTasks) | function | ×2 | ×2 | The pending tasks that never can start: a task they wait for, directly or through others, is cancelled. | `packages/agent-factory/src/views/cards.ts:134-147` |
| [`waveCard`](#interface-waveCard) | function | ×2 | ×12 | A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings. | `packages/agent-factory/src/views/cards.ts:280-322` |
| [`waveState`](#interface-waveState) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/cards.ts:149-153` |
| [`workspaceCard`](#interface-workspaceCard) | function | ×2 | ×9 | A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and idle expiry. | `packages/agent-factory/src/views/cards.ts:369-390` |
| [`blockedTasksCard`](#interface-blockedTasksCard) | function | ×1 | ×1 | Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log. | `packages/agent-factory/src/views/cards.ts:204-216` |
| [`changeRow`](#interface-changeRow) | function | ×1 | ×1 | The row naming a changed part: added, removed or changed, by path and section. | `packages/agent-factory/src/views/cards.ts:900-903` |
| [`contractCard`](#interface-contractCard) | function | ×1 | ×2 | `contracts.apply` changed a contract the wave's done tasks worked by. | `packages/agent-factory/src/views/cards.ts:908-915` |
| [`failureExcerpt`](#interface-failureExcerpt) | function | ×1 | ×1 | The first lines of a task's failure (`&lt;argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed… | `packages/agent-factory/src/views/cards.ts:184-188` |
| [`insightsCard`](#interface-insightsCard) | function | ×1 | ×1 | The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a… | `packages/agent-factory/src/views/cards.ts:628-667` |
| [`promotionCard`](#interface-promotionCard) | function | ×1 | ×1 | A promotion just started. | `packages/agent-factory/src/views/cards.ts:464-468` |
| [`releaseCard`](#interface-releaseCard) | function | ×1 | ×1 | The release the factory runs against master: what waits, what runs, the last promotion. | `packages/agent-factory/src/views/cards.ts:441-454` |
| [`slotWait`](#interface-slotWait) | constant | ×1 | ×1 | What a runner waits for (`waitingForSlot`), empty when nothing. | `packages/agent-factory/src/views/cards.ts:72` |
| [`taskNoticeCard`](#interface-taskNoticeCard) | function | ×1 | ×1 | A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole. | `packages/agent-factory/src/views/cards.ts:196-201` |
| [`taskState`](#interface-taskState) | function | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:95-97` |
| [`waveNoticeCard`](#interface-waveNoticeCard) | function | ×1 | ×3 | A wave as a notice shows it: one status row (its tasks by state), only the tasks named by `changed` (their keys;… | `packages/agent-factory/src/views/cards.ts:251-277` |
| [`waveTableCard`](#interface-waveTableCard) | function | ×1 | ×1 | A wave's table: one CSV line per agent, then the sums by role; the flow and the estimate note as rows. | `packages/agent-factory/src/views/cards.ts:577-602` |
| [`workspaceSyncCard`](#interface-workspaceSyncCard) | function | ×1 | ×1 | A workspace's sync: what merged, the conflict it left, the packages reinstalled. | `packages/agent-factory/src/views/cards.ts:400-410` |
| [`workspacesCard`](#interface-workspacesCard) | function | ×1 | ×1 | The workspaces that hold a worktree, one row each. | `packages/agent-factory/src/views/cards.ts:393-397` |
| [`BriefOptions`](#interface-BriefOptions) | type | ×0 | ×0 | How a notice's brief departs from its card: `withText` keeps the card's text verbatim (a question or message the… | `packages/agent-factory/src/views/cards.ts:1047` |
| [`cardLine`](#interface-cardLine) | function | ×0 | ×0 | A card as one line: its head, the rows labelled `LINE_ROW_LABELS`, then `next:`. | `packages/agent-factory/src/views/cards.ts:982-987` |
| [`cardTask`](#interface-cardTask) | function | ×0 | ×0 | A task: its title, state (`interrupted` over its own) and, once merged, its commit (a wave task's title is its commit's… | `packages/agent-factory/src/views/cards.ts:169-172` |
| [`cardText`](#interface-cardText) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/cards.ts:961-976` |
| [`contextLines`](#interface-contextLines) | function | ×0 | ×0 | Context cost per role: tokens summed and median per agent, cache share, and the launch context by part. | `packages/agent-factory/src/views/cards.ts:692-701` |
| [`errorLines`](#interface-errorLines) | function | ×0 | ×0 | Provider events: counts by kind, incidents by provider, then the latest events. | `packages/agent-factory/src/views/cards.ts:796-811` |
| [`failureLines`](#interface-failureLines) | function | ×0 | ×0 | The tools with most failed calls, by role. | `packages/agent-factory/src/views/cards.ts:753-758` |
| [`overheadLines`](#interface-overheadLines) | function | ×0 | ×0 | Orchestration overhead: cost and output of orchestrators, architects and scouts, and each wave's time to its first task. | `packages/agent-factory/src/views/cards.ts:734-740` |
| [`parallelismLines`](#interface-parallelismLines) | function | ×0 | ×0 | Effective parallelism per wave (agent time over wall time) and its five numbers. | `packages/agent-factory/src/views/cards.ts:743-750` |
| [`runtimeLines`](#interface-runtimeLines) | function | ×0 | ×0 | Runtime: the parts of the summed wall time with its gates and slowest gate steps, then each wave's parts. | `packages/agent-factory/src/views/cards.ts:709-722` |
| [`specificationOutcomeLines`](#interface-specificationOutcomeLines) | function | ×0 | ×0 | Each specification's inputs against its outcome; nothing in a wave scope. | `packages/agent-factory/src/views/cards.ts:814-825` |
| [`toolInputLines`](#interface-toolInputLines) | function | ×0 | ×0 | Per role: the tools with the largest share of its tool input, an estimate from characters. | `packages/agent-factory/src/views/cards.ts:725-731` |
| [`waitingLines`](#interface-waitingLines) | function | ×0 | ×0 | Per role: the share of its wall time spent waiting, and its rows that waited the largest share. | `packages/agent-factory/src/views/cards.ts:773-780` |

<a id="interface-notice"></a>

**`notice`** · `packages/agent-factory/src/views/cards.ts:1072-1075` · function · ×6 files · ×19 uses

```ts
export function notice(key: string, origin: string, title: string, build: () => FactoryCard, options: BriefOptions = {}): Notice
```

The notice `key` to `origin` of the card `build` makes; a card that cannot be built is a quiet one titled `title`.

<a id="interface-lineNotice"></a>

**`lineNotice`** · `packages/agent-factory/src/views/cards.ts:1078-1082` · function · ×4 files · ×9 uses

```ts
export function lineNotice(key: string, origin: string, title: string, build: () => FactoryCard): Notice
```

`notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`.

<a id="interface-decision"></a>

**`decision`** · `packages/agent-factory/src/views/cards.ts:918-921` · function · ×3 files · ×13 uses

```ts
export function decision(subject: FactoryCard, title: string, text?: string, rows?: CardRow[]): FactoryCard
```

A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given) instead of the subject's.

<a id="interface-fenced"></a>

**`fenced`** · `packages/agent-factory/src/views/cards.ts:65-68` · function · ×2 files · ×3 uses

```ts
export function fenced(text: string | null | undefined, lang = ""): string | undefined
```

`text` as a fenced block (output, logs): code, never markdown.

<a id="interface-present"></a>

**`present`** · `packages/agent-factory/src/views/cards.ts:995-1005` · function · ×2 files · ×2 uses

```ts
export function present(build: () => FactoryCard | FactoryCard[], fallback: string, keepPaths = false, sent: unknown[] = []): { card: FactoryCard; text: string }
```

The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of
them, scrubbed (`keepPaths`: see `scrub`); the file of a log or report row always stays whole. A build that throws is a quiet card titled `fallback`, and that its text.
The text leaves out the card's text and rows that are one of `sent` (the request or message the agent sent): the card
shows it to people, the agent holds it already.

<a id="interface-proofCard"></a>

**`proofCard`** · `packages/agent-factory/src/views/cards.ts:413-428` · function · ×2 files · ×3 uses

```ts
export function proofCard(proof: ProofView, title: string, tone: CardTone = "quiet"): FactoryCard
```

A gate proof: id, state, branch and commit, each step; the failing step's tail as text.

<a id="interface-scoutCard"></a>

**`scoutCard`** · `packages/agent-factory/src/views/cards.ts:330-344` · function · ×2 files · ×4 uses

```ts
export function scoutCard(scout: ScoutView, title: string, tone: CardTone = "quiet"): FactoryCard
```

<a id="interface-scoutEndTitle"></a>

**`scoutEndTitle`** · `packages/agent-factory/src/views/cards.ts:326-328` · function · ×2 files · ×2 uses

```ts
export function scoutEndTitle(scout: ScoutView): string
```

`scout <id> reported`, or how it ended.

<a id="interface-taskCard"></a>

**`taskCard`** · `packages/agent-factory/src/views/cards.ts:105-131` · function · ×2 files · ×8 uses

```ts
export function taskCard(task: TaskView, title: string, tone: CardTone = "quiet", kind: CardKind = "task"): FactoryCard
```

<a id="interface-unreachableTasks"></a>

**`unreachableTasks`** · `packages/agent-factory/src/views/cards.ts:134-147` · function · ×2 files · ×2 uses

```ts
export function unreachableTasks(tasks: WaveView["tasks"]): string[]
```

The pending tasks that never can start: a task they wait for, directly or through others, is cancelled.

<a id="interface-waveCard"></a>

**`waveCard`** · `packages/agent-factory/src/views/cards.ts:280-322` · function · ×2 files · ×12 uses

```ts
export function waveCard(view: WaveView, title: string, tone: CardTone = "quiet", kind: CardKind = "wave"): FactoryCard
```

A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings.

<a id="interface-waveState"></a>

**`waveState`** · `packages/agent-factory/src/views/cards.ts:149-153` · function · ×2 files · ×2 uses

```ts
export function waveState(view: WaveView): string
```

<a id="interface-workspaceCard"></a>

**`workspaceCard`** · `packages/agent-factory/src/views/cards.ts:369-390` · function · ×2 files · ×9 uses

```ts
export function workspaceCard(workspace: WorkspaceView, title: string): FactoryCard
```

A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and idle expiry.

<a id="interface-blockedTasksCard"></a>

**`blockedTasksCard`** · `packages/agent-factory/src/views/cards.ts:204-216` · function · ×1 files · ×1 uses

```ts
export function blockedTasksCard(tasks: readonly TaskView[], title: string): FactoryCard
```

Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log.

<a id="interface-changeRow"></a>

**`changeRow`** · `packages/agent-factory/src/views/cards.ts:900-903` · function · ×1 files · ×1 uses

```ts
export function changeRow(change: ContractChange): CardRow
```

The row naming a changed part: added, removed or changed, by path and section.

<a id="interface-contractCard"></a>

**`contractCard`** · `packages/agent-factory/src/views/cards.ts:908-915` · function · ×1 files · ×2 uses

```ts
export function contractCard(view: WaveView, name: string, changes: readonly ContractChange[], done: readonly string[]): FactoryCard
```

`contracts.apply` changed a contract the wave's done tasks worked by.

<a id="interface-failureExcerpt"></a>

**`failureExcerpt`** · `packages/agent-factory/src/views/cards.ts:184-188` · function · ×1 files · ×1 uses

```ts
export function failureExcerpt(failure: string): string[]
```

The first lines of a task's failure (`<argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed
step, then the output from its first error line on (from its start when no line names one). Its first two lines are
the failure's cause (`notify.ts` groups blocks by them).

<a id="interface-insightsCard"></a>

**`insightsCard`** · `packages/agent-factory/src/views/cards.ts:628-667` · function · ×1 files · ×1 uses

```ts
export function insightsCard(answer: Insights): FactoryCard
```

The `insights` answer for an agent: totals, a line per role, the outliers by role and metric and, over all waves, a line per landed plan; then a block per section.

<a id="interface-promotionCard"></a>

**`promotionCard`** · `packages/agent-factory/src/views/cards.ts:464-468` · function · ×1 files · ×1 uses

```ts
export function promotionCard(promotion: Promotion): FactoryCard
```

A promotion just started.

<a id="interface-releaseCard"></a>

**`releaseCard`** · `packages/agent-factory/src/views/cards.ts:441-454` · function · ×1 files · ×1 uses

```ts
export function releaseCard(status: ReleaseStatus): FactoryCard
```

The release the factory runs against master: what waits, what runs, the last promotion.

<a id="interface-slotWait"></a>

**`slotWait`** · `packages/agent-factory/src/views/cards.ts:72` · constant · ×1 files · ×1 uses

```ts
export const slotWait
```

What a runner waits for (`waitingForSlot`), empty when nothing.

<a id="interface-taskNoticeCard"></a>

**`taskNoticeCard`** · `packages/agent-factory/src/views/cards.ts:196-201` · function · ×1 files · ×1 uses

```ts
export function taskNoticeCard(task: TaskView, title: string): FactoryCard
```

A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole.

<a id="interface-taskState"></a>

**`taskState`** · `packages/agent-factory/src/views/cards.ts:95-97` · function · ×1 files · ×2 uses

```ts
export function taskState(task: Pick<TaskView, "interrupted" | "state">): string
```

<a id="interface-waveNoticeCard"></a>

**`waveNoticeCard`** · `packages/agent-factory/src/views/cards.ts:251-277` · function · ×1 files · ×3 uses

```ts
export function waveNoticeCard(view: WaveView, title: string, tone: CardTone, changed?: ReadonlySet<string>): FactoryCard
```

A wave as a notice shows it: one status row (its tasks by state), only the tasks named by `changed` (their keys;
undefined: every started task), its scouts by id and state, and the facts of its stage. The whole view stays with
`waves.get` (`waveCard`).

<a id="interface-waveTableCard"></a>

**`waveTableCard`** · `packages/agent-factory/src/views/cards.ts:577-602` · function · ×1 files · ×1 uses

```ts
export function waveTableCard(table: WaveTable): FactoryCard
```

A wave's table: one CSV line per agent, then the sums by role; the flow and the estimate note as rows.

<a id="interface-workspaceSyncCard"></a>

**`workspaceSyncCard`** · `packages/agent-factory/src/views/cards.ts:400-410` · function · ×1 files · ×1 uses

```ts
export function workspaceSyncCard(sync: WorkspaceSync, id: string): FactoryCard
```

A workspace's sync: what merged, the conflict it left, the packages reinstalled.

<a id="interface-workspacesCard"></a>

**`workspacesCard`** · `packages/agent-factory/src/views/cards.ts:393-397` · function · ×1 files · ×1 uses

```ts
export function workspacesCard({ workspaces }: WorkspacesListAnswer): FactoryCard
```

The workspaces that hold a worktree, one row each.

<a id="interface-BriefOptions"></a>

**`BriefOptions`** · `packages/agent-factory/src/views/cards.ts:1047` · type · ×0 files · ×0 uses

```ts
export type BriefOptions
```

How a notice's brief departs from its card: `withText` keeps the card's text verbatim (a question or message the
supervisor acts on exactly); `details` names where the rest is read when the card cannot (a plan's store).

<a id="interface-cardLine"></a>

**`cardLine`** · `packages/agent-factory/src/views/cards.ts:982-987` · function · ×0 files · ×0 uses

```ts
export function cardLine(built: FactoryCard): string
```

A card as one line: its head, the rows labelled `LINE_ROW_LABELS`, then `next:`.

<a id="interface-cardTask"></a>

**`cardTask`** · `packages/agent-factory/src/views/cards.ts:169-172` · function · ×0 files · ×0 uses

```ts
export function cardTask({ key, title, state, interrupted, merged }: { key: string; title: string; state: string; interrupted: boolean; merged: string | null }): CardTask
```

A task: its title, state (`interrupted` over its own) and, once merged, its commit (a wave task's title is its commit's subject).

<a id="interface-cardText"></a>

**`cardText`** · `packages/agent-factory/src/views/cards.ts:961-976` · function · ×0 files · ×0 uses

```ts
export function cardText(built: FactoryCard): string
```

<a id="interface-contextLines"></a>

**`contextLines`** · `packages/agent-factory/src/views/cards.ts:692-701` · function · ×0 files · ×0 uses

```ts
export function contextLines(context: Partial<Record<string, RoleContext>>): string[]
```

Context cost per role: tokens summed and median per agent, cache share, and the launch context by part.

<a id="interface-errorLines"></a>

**`errorLines`** · `packages/agent-factory/src/views/cards.ts:796-811` · function · ×0 files · ×0 uses

```ts
export function errorLines(errors: ErrorLog | null): string[]
```

Provider events: counts by kind, incidents by provider, then the latest events.

<a id="interface-failureLines"></a>

**`failureLines`** · `packages/agent-factory/src/views/cards.ts:753-758` · function · ×0 files · ×0 uses

```ts
export function failureLines(failures: readonly ToolFailures[] | null): string[]
```

The tools with most failed calls, by role.

<a id="interface-overheadLines"></a>

**`overheadLines`** · `packages/agent-factory/src/views/cards.ts:734-740` · function · ×0 files · ×0 uses

```ts
export function overheadLines({ cost, costShare, output, outputShare, firstTask }: OrchestrationOverhead): string[]
```

Orchestration overhead: cost and output of orchestrators, architects and scouts, and each wave's time to its first task.

<a id="interface-parallelismLines"></a>

**`parallelismLines`** · `packages/agent-factory/src/views/cards.ts:743-750` · function · ×0 files · ×0 uses

```ts
export function parallelismLines({ waves, box }: ParallelismInsight): string[]
```

Effective parallelism per wave (agent time over wall time) and its five numbers.

<a id="interface-runtimeLines"></a>

**`runtimeLines`** · `packages/agent-factory/src/views/cards.ts:709-722` · function · ×0 files · ×0 uses

```ts
export function runtimeLines(runtime: RuntimeInsight): string[]
```

Runtime: the parts of the summed wall time with its gates and slowest gate steps, then each wave's parts.

<a id="interface-specificationOutcomeLines"></a>

**`specificationOutcomeLines`** · `packages/agent-factory/src/views/cards.ts:814-825` · function · ×0 files · ×0 uses

```ts
export function specificationOutcomeLines(specifications: readonly SpecificationOutcome[] | null): string[]
```

Each specification's inputs against its outcome; nothing in a wave scope.

<a id="interface-toolInputLines"></a>

**`toolInputLines`** · `packages/agent-factory/src/views/cards.ts:725-731` · function · ×0 files · ×0 uses

```ts
export function toolInputLines(toolInput: Partial<Record<string, ToolInputShare[]>>): string[]
```

Per role: the tools with the largest share of its tool input, an estimate from characters.

<a id="interface-waitingLines"></a>

**`waitingLines`** · `packages/agent-factory/src/views/cards.ts:773-780` · function · ×0 files · ×0 uses

```ts
export function waitingLines(waiting: Partial<Record<string, RoleWaiting>>): string[]
```

Per role: the share of its wall time spent waiting, and its rows that waited the largest share.
