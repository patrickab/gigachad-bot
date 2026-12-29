# `packages/agent-factory/src/views/cards.ts`

Builds the cards of tasks, waves and other factory events, and the text and notices an agent reads from them.

A card is the structured summary of a task, wave, scout, workspace, gate proof, release or decision. Building it here once means the terminal and the chat bot only render it, and the agent reads the same content as text. Notices to the supervising session are made here too, cut to what it needs to act on.

Consumes:
- The views of tasks, waves, scouts, workspaces, proofs and promotions as the factory answers them, a wave's standstill, its list of tasks that can never start and a workspace's accepted actions among them
- The card model of the base layer, and the text scrubbing for agents

Provides:
- Cards for all surfaces, complete: a surface computes nothing itself
- The agent's text of a card, without what the agent itself just sent, scrubbed as the caller chooses: log and report files keep their uuids whole, or all paths are kept, or nothing is scrubbed
- Notices: the full text and card for the transcript, a brief of about three lines for the agent's context; a merged wave's notice with a user summary has the brief as its text and holds the summary whole
- The row helper and rate precision that the insights card in stats/ shares
- The rule for which tasks of a wave are shown as never able to start (only in stage building), the wording of a wait for a slot, both shared with the work tree, and which standstill a wave shows, shared with the notices

Invariants:
- Pure: no I/O and no import of Pi
- A card that cannot be built becomes a quiet card with the fallback title that names the error and, when known, its subject, never a failure: the action already happened
- Tone `attention` only for what needs a ruling
- A card has no undefined field and no empty list, so it survives a JSON round trip unchanged
- Which actions a workspace's state accepts comes from the view's `actions`; the card only adds guidance, and leaves out what that guidance names or what does nothing

Facts:
- A card's cost is in cents while every other cost is in dollars: convert at the boundary
- Row labels are a contract: the brief, the one-line notice, the details pointer and the agent text's kept paths pick rows by label (`why`, `waiting waves`, `interrupted tasks`, `gates failed`, `failing`, `error`, `log`, `report`, `open points`, `plan`, `next`), so renaming a label silently drops it
- The subject of a failed notice's card is read from the notice key, which names one only when it starts with `task`, `wave`, `scout` or `proof`
- A card's finding shows its claim, else its text; a published finding's failing scenario and fix are then not on the card
- A failed workspace review reads `failed: <reason>` and shows no findings
- A wave that stands still, and is not interrupted, reads `standing still` instead of its stage; its `why` row is the standstill's reason and its `next` row names the actions that help instead of the valid ones
- A blocked task's notice puts its log row before the last row, relying on `next` being last
- The first two lines of a failure excerpt are the failure's cause: the notifier groups blocked tasks by them
- A brief with `withText` keeps a question whole and so can exceed three lines
- A landed or released workspace still accepts `workspaces.release`, which its card leaves out because it does nothing there
- The card of the `insights` answer is not here: `stats/insights-card.ts` builds it
- A user summary in a brief is not scrubbed: routes and paths in it are meant for the user, and the scrubbing would replace them

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](agent-view.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](../actions/actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-planner.ts`](../actions/actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-release.ts`](../actions/actions-release.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](../stats/insights-card.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`notice`](#interface-notice) | function | ×7 | ×23 | The notice `key` to `origin` of the card `build` makes; one that cannot be built names the error and the subject of… | `packages/agent-factory/src/views/cards.ts:816-819` |
| [`lineNotice`](#interface-lineNotice) | function | ×4 | ×9 | `notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`. | `packages/agent-factory/src/views/cards.ts:828-832` |
| [`decision`](#interface-decision) | function | ×3 | ×12 | A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given)… | `packages/agent-factory/src/views/cards.ts:623-626` |
| [`fenced`](#interface-fenced) | function | ×2 | ×4 | `text` as a fenced block (output, logs): code, never markdown. | `packages/agent-factory/src/views/cards.ts:45-48` |
| [`present`](#interface-present) | function | ×2 | ×2 | The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of… | `packages/agent-factory/src/views/cards.ts:733-745` |
| [`proofCard`](#interface-proofCard) | function | ×2 | ×3 | A gate proof: id, state, branch and commit, each step; the failing step's tail as text. | `packages/agent-factory/src/views/cards.ts:415-430` |
| [`scoutCard`](#interface-scoutCard) | function | ×2 | ×4 | A scout: id, state, cost, concern; the report as text, else what it wrote so far. | `packages/agent-factory/src/views/cards.ts:324-338` |
| [`scoutEndTitle`](#interface-scoutEndTitle) | function | ×2 | ×2 | `scout &lt;id> reported`, or how it ended. | `packages/agent-factory/src/views/cards.ts:319-321` |
| [`shownStandstill`](#interface-shownStandstill) | constant | ×2 | ×3 | The standstill a wave's card and notice show; null for an interrupted wave, which they call that instead. | `packages/agent-factory/src/views/cards.ts:116` |
| [`taskCard`](#interface-taskCard) | function | ×2 | ×8 | A task: its id, tag, state, cost and every fact of its state; the question, the failure or the coder's last message as… | `packages/agent-factory/src/views/cards.ts:87-113` |
| [`waveCard`](#interface-waveCard) | function | ×2 | ×11 | A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings. | `packages/agent-factory/src/views/cards.ts:287-316` |
| [`waveState`](#interface-waveState) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/cards.ts:118-121` |
| [`workspaceCard`](#interface-workspaceCard) | function | ×2 | ×9 | A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and what to do… | `packages/agent-factory/src/views/cards.ts:370-392` |
| [`Keeps`](#interface-Keeps) | type | ×1 | ×1 | What the agent's text keeps unscrubbed: besides the files of log and report rows, `paths` (`scrub`'s `keepPaths`) or… | `packages/agent-factory/src/views/cards.ts:706` |
| [`RATE_DECIMALS`](#interface-RATE_DECIMALS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:480` |
| [`blockedTasksCard`](#interface-blockedTasksCard) | function | ×1 | ×1 | Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log. | `packages/agent-factory/src/views/cards.ts:186-198` |
| [`changeRow`](#interface-changeRow) | function | ×1 | ×1 | The row naming a changed part: added, removed or changed, by path and section. | `packages/agent-factory/src/views/cards.ts:605-608` |
| [`contractCard`](#interface-contractCard) | function | ×1 | ×2 | `contracts.apply` changed a contract the wave's done tasks worked by. | `packages/agent-factory/src/views/cards.ts:613-620` |
| [`failureExcerpt`](#interface-failureExcerpt) | function | ×1 | ×1 | The first lines of a task's failure (`&lt;argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed… | `packages/agent-factory/src/views/cards.ts:166-170` |
| [`neverStarting`](#interface-neverStarting) | constant | ×1 | ×1 | The tasks a building wave can never start, empty in any other stage and when there are none. | `packages/agent-factory/src/views/cards.ts:54` |
| [`promotionCard`](#interface-promotionCard) | function | ×1 | ×1 | A promotion just started. | `packages/agent-factory/src/views/cards.ts:466-470` |
| [`releaseCard`](#interface-releaseCard) | function | ×1 | ×1 | The release the factory runs against master: what waits, what runs, the last promotion. | `packages/agent-factory/src/views/cards.ts:443-456` |
| [`row`](#interface-row) | constant | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:50` |
| [`slotWait`](#interface-slotWait) | constant | ×1 | ×1 | What a runner waits for (`waitingForSlot`), empty when nothing. | `packages/agent-factory/src/views/cards.ts:52` |
| [`summaryNotice`](#interface-summaryNotice) | function | ×1 | ×1 | `notice` of a card with a summary for the user, its text the brief: the summary whole, no other detail. | `packages/agent-factory/src/views/cards.ts:822-825` |
| [`taskNoticeCard`](#interface-taskNoticeCard) | function | ×1 | ×1 | A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole. | `packages/agent-factory/src/views/cards.ts:178-183` |
| [`taskState`](#interface-taskState) | function | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:77-79` |
| [`waveNoticeCard`](#interface-waveNoticeCard) | function | ×1 | ×3 | A wave as a notice shows it: one status row (its tasks by state), only the tasks named by `changed` (their keys;… | `packages/agent-factory/src/views/cards.ts:269-284` |
| [`waveTableCard`](#interface-waveTableCard) | function | ×1 | ×1 | A wave's table: one CSV line per agent, then the sums by role; the flow and the estimate note as rows. | `packages/agent-factory/src/views/cards.ts:577-602` |
| [`workspaceSyncCard`](#interface-workspaceSyncCard) | function | ×1 | ×1 | A workspace's sync: what merged, the conflict it left, the packages reinstalled. | `packages/agent-factory/src/views/cards.ts:402-412` |
| [`workspacesCard`](#interface-workspacesCard) | function | ×1 | ×1 | The workspaces that hold a worktree, one row each. | `packages/agent-factory/src/views/cards.ts:395-399` |
| [`BriefOptions`](#interface-BriefOptions) | type | ×0 | ×0 | How a notice's brief departs from its card: `withText` keeps the card's text verbatim (a question or message the… | `packages/agent-factory/src/views/cards.ts:787` |
| [`cardLine`](#interface-cardLine) | function | ×0 | ×0 | A card as one line: its `headLine`, then `next:`. | `packages/agent-factory/src/views/cards.ts:697-700` |
| [`cardTask`](#interface-cardTask) | function | ×0 | ×0 | A task: its title, state (`interrupted` over its own) and, once merged, its commit (a wave task's title is its commit's… | `packages/agent-factory/src/views/cards.ts:151-154` |
| [`cardText`](#interface-cardText) | function | ×0 | ×0 | A card as the agent reads it: one header line (`cardHead`), `label: text` per row, one line per finding, the text as it… | `packages/agent-factory/src/views/cards.ts:670-685` |

<a id="interface-notice"></a>

**`notice`** · `packages/agent-factory/src/views/cards.ts:816-819` · function · ×7 files · ×23 uses

```ts
export function notice(key: string, origin: string, title: string, build: () => FactoryCard, options: BriefOptions = {}): Notice
```

The notice `key` to `origin` of the card `build` makes; one that cannot be built names the error and the subject of `key`.

<a id="interface-lineNotice"></a>

**`lineNotice`** · `packages/agent-factory/src/views/cards.ts:828-832` · function · ×4 files · ×9 uses

```ts
export function lineNotice(key: string, origin: string, title: string, build: () => FactoryCard): Notice
```

`notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`.

<a id="interface-decision"></a>

**`decision`** · `packages/agent-factory/src/views/cards.ts:623-626` · function · ×3 files · ×12 uses

```ts
export function decision(subject: FactoryCard, title: string, text?: string, rows?: CardRow[]): FactoryCard
```

A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given) instead of the subject's.

<a id="interface-fenced"></a>

**`fenced`** · `packages/agent-factory/src/views/cards.ts:45-48` · function · ×2 files · ×4 uses

```ts
export function fenced(text: string | null | undefined, lang = ""): string | undefined
```

`text` as a fenced block (output, logs): code, never markdown.

<a id="interface-present"></a>

**`present`** · `packages/agent-factory/src/views/cards.ts:733-745` · function · ×2 files · ×2 uses

```ts
export function present(build: () => FactoryCard | FactoryCard[], fallback: string, keeps: Keeps = "files", sent: unknown[] = [], subject?: CardSubject): { card: FactoryCard; text: string }
```

The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of
them, scrubbed but for what `keeps` names. A build that throws is a quiet card titled `fallback` that names the error
and `subject`, and its text.
The text leaves out the card's text and rows that are one of `sent` (the request or message the agent sent): the card
shows it to people, the agent holds it already.

<a id="interface-proofCard"></a>

**`proofCard`** · `packages/agent-factory/src/views/cards.ts:415-430` · function · ×2 files · ×3 uses

```ts
export function proofCard(proof: ProofView, title: string, tone: CardTone = "quiet"): FactoryCard
```

A gate proof: id, state, branch and commit, each step; the failing step's tail as text.

<a id="interface-scoutCard"></a>

**`scoutCard`** · `packages/agent-factory/src/views/cards.ts:324-338` · function · ×2 files · ×4 uses

```ts
export function scoutCard(scout: ScoutView, title: string): FactoryCard
```

A scout: id, state, cost, concern; the report as text, else what it wrote so far.

<a id="interface-scoutEndTitle"></a>

**`scoutEndTitle`** · `packages/agent-factory/src/views/cards.ts:319-321` · function · ×2 files · ×2 uses

```ts
export function scoutEndTitle(scout: ScoutView): string
```

`scout <id> reported`, or how it ended.

<a id="interface-shownStandstill"></a>

**`shownStandstill`** · `packages/agent-factory/src/views/cards.ts:116` · constant · ×2 files · ×3 uses

```ts
export const shownStandstill
```

The standstill a wave's card and notice show; null for an interrupted wave, which they call that instead.

<a id="interface-taskCard"></a>

**`taskCard`** · `packages/agent-factory/src/views/cards.ts:87-113` · function · ×2 files · ×8 uses

```ts
export function taskCard(task: TaskView, title: string, tone: CardTone = "quiet"): FactoryCard
```

A task: its id, tag, state, cost and every fact of its state; the question, the failure or the coder's last message as text.

<a id="interface-waveCard"></a>

**`waveCard`** · `packages/agent-factory/src/views/cards.ts:287-316` · function · ×2 files · ×11 uses

```ts
export function waveCard(view: WaveView, title: string, tone: CardTone = "quiet"): FactoryCard
```

A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings.

<a id="interface-waveState"></a>

**`waveState`** · `packages/agent-factory/src/views/cards.ts:118-121` · function · ×2 files · ×2 uses

```ts
export function waveState(view: WaveView): string
```

<a id="interface-workspaceCard"></a>

**`workspaceCard`** · `packages/agent-factory/src/views/cards.ts:370-392` · function · ×2 files · ×9 uses

```ts
export function workspaceCard(workspace: WorkspaceView, title: string): FactoryCard
```

A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and what to do next.

<a id="interface-Keeps"></a>

**`Keeps`** · `packages/agent-factory/src/views/cards.ts:706` · type · ×1 files · ×1 uses

```ts
export type Keeps
```

What the agent's text keeps unscrubbed: besides the files of log and report rows, `paths` (`scrub`'s `keepPaths`) or
`everything`, for a view that holds another sender's words and scrubs the rest itself.

<a id="interface-RATE_DECIMALS"></a>

**`RATE_DECIMALS`** · `packages/agent-factory/src/views/cards.ts:480` · constant · ×1 files · ×2 uses

```ts
export const RATE_DECIMALS
```

<a id="interface-blockedTasksCard"></a>

**`blockedTasksCard`** · `packages/agent-factory/src/views/cards.ts:186-198` · function · ×1 files · ×1 uses

```ts
export function blockedTasksCard(tasks: readonly TaskView[], title: string): FactoryCard
```

Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log.

<a id="interface-changeRow"></a>

**`changeRow`** · `packages/agent-factory/src/views/cards.ts:605-608` · function · ×1 files · ×1 uses

```ts
export function changeRow(change: ContractChange): CardRow
```

The row naming a changed part: added, removed or changed, by path and section.

<a id="interface-contractCard"></a>

**`contractCard`** · `packages/agent-factory/src/views/cards.ts:613-620` · function · ×1 files · ×2 uses

```ts
export function contractCard(view: WaveView, name: string, changes: readonly ContractChange[], done: readonly string[]): FactoryCard
```

`contracts.apply` changed a contract the wave's done tasks worked by.

<a id="interface-failureExcerpt"></a>

**`failureExcerpt`** · `packages/agent-factory/src/views/cards.ts:166-170` · function · ×1 files · ×1 uses

```ts
export function failureExcerpt(failure: string): string[]
```

The first lines of a task's failure (`<argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed
step, then the output from its first error line on (from its start when no line names one). Its first two lines are
the failure's cause (`notify.ts` groups blocks by them).

<a id="interface-neverStarting"></a>

**`neverStarting`** · `packages/agent-factory/src/views/cards.ts:54` · constant · ×1 files · ×1 uses

```ts
export const neverStarting
```

The tasks a building wave can never start, empty in any other stage and when there are none.

<a id="interface-promotionCard"></a>

**`promotionCard`** · `packages/agent-factory/src/views/cards.ts:466-470` · function · ×1 files · ×1 uses

```ts
export function promotionCard(promotion: Promotion): FactoryCard
```

A promotion just started.

<a id="interface-releaseCard"></a>

**`releaseCard`** · `packages/agent-factory/src/views/cards.ts:443-456` · function · ×1 files · ×1 uses

```ts
export function releaseCard(status: ReleaseStatus): FactoryCard
```

The release the factory runs against master: what waits, what runs, the last promotion.

<a id="interface-row"></a>

**`row`** · `packages/agent-factory/src/views/cards.ts:50` · constant · ×1 files · ×2 uses

```ts
export const row
```

<a id="interface-slotWait"></a>

**`slotWait`** · `packages/agent-factory/src/views/cards.ts:52` · constant · ×1 files · ×1 uses

```ts
export const slotWait
```

What a runner waits for (`waitingForSlot`), empty when nothing.

<a id="interface-summaryNotice"></a>

**`summaryNotice`** · `packages/agent-factory/src/views/cards.ts:822-825` · function · ×1 files · ×1 uses

```ts
export function summaryNotice(key: string, origin: string, title: string, build: () => FactoryCard): Notice
```

`notice` of a card with a summary for the user, its text the brief: the summary whole, no other detail.

<a id="interface-taskNoticeCard"></a>

**`taskNoticeCard`** · `packages/agent-factory/src/views/cards.ts:178-183` · function · ×1 files · ×1 uses

```ts
export function taskNoticeCard(task: TaskView, title: string): FactoryCard
```

A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole.

<a id="interface-taskState"></a>

**`taskState`** · `packages/agent-factory/src/views/cards.ts:77-79` · function · ×1 files · ×2 uses

```ts
export function taskState(task: Pick<TaskView, "interrupted" | "state">): string
```

<a id="interface-waveNoticeCard"></a>

**`waveNoticeCard`** · `packages/agent-factory/src/views/cards.ts:269-284` · function · ×1 files · ×3 uses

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

**`workspaceSyncCard`** · `packages/agent-factory/src/views/cards.ts:402-412` · function · ×1 files · ×1 uses

```ts
export function workspaceSyncCard(sync: WorkspaceSync, id: string): FactoryCard
```

A workspace's sync: what merged, the conflict it left, the packages reinstalled.

<a id="interface-workspacesCard"></a>

**`workspacesCard`** · `packages/agent-factory/src/views/cards.ts:395-399` · function · ×1 files · ×1 uses

```ts
export function workspacesCard({ workspaces }: WorkspacesListAnswer): FactoryCard
```

The workspaces that hold a worktree, one row each.

<a id="interface-BriefOptions"></a>

**`BriefOptions`** · `packages/agent-factory/src/views/cards.ts:787` · type · ×0 files · ×0 uses

```ts
export type BriefOptions
```

How a notice's brief departs from its card: `withText` keeps the card's text verbatim (a question or message the
supervisor acts on exactly); `details` names where the rest is read when the card cannot (a plan's store).

<a id="interface-cardLine"></a>

**`cardLine`** · `packages/agent-factory/src/views/cards.ts:697-700` · function · ×0 files · ×0 uses

```ts
export function cardLine(built: FactoryCard): string
```

A card as one line: its `headLine`, then `next:`.

<a id="interface-cardTask"></a>

**`cardTask`** · `packages/agent-factory/src/views/cards.ts:151-154` · function · ×0 files · ×0 uses

```ts
export function cardTask({ key, title, state, interrupted, merged }: { key: string; title: string; state: string; interrupted: boolean; merged: string | null }): CardTask
```

A task: its title, state (`interrupted` over its own) and, once merged, its commit (a wave task's title is its commit's subject).

<a id="interface-cardText"></a>

**`cardText`** · `packages/agent-factory/src/views/cards.ts:670-685` · function · ×0 files · ×0 uses

```ts
export function cardText(built: FactoryCard): string
```

A card as the agent reads it: one header line (`cardHead`), `label: text` per row, one line per finding, the text as
it is (a report is read whole), then `next:`.
