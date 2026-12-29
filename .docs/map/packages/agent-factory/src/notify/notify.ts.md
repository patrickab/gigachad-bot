# `packages/agent-factory/src/notify/notify.ts`

Decides which events of tasks and waves a supervising session is told about, and how each notice reads.

A supervisor starts work and goes on with other things; these rules turn state into the few messages it needs: a question, a block, a standstill, a merge, a long silence. They do no I/O. The look that calls them claims the notices, and a notifier delivers them, in the Pi plugin or in the tool server for bound supervisor threads.

Consumes:
- Views of tasks and waves with their event logs
- Items of other areas, such as scouts and gate proofs, whose notices the caller supplies through a function
- A waiting pool message as the pools word it, handed in one by one

Provides:
- All notices the current state gives, delivered or not; the caller filters out what was sent through `undeliveredNotices`
- The key of the note that left a coder's present question to the supervisor, for the decision that answers it
- Notes on other sessions' work that concerns this one: a moved target branch, a broken environment, a changed contract
- Grouping of tasks blocked by one cause and folding of outdated information into one line per plan
- When the first held group of blocked tasks is due, from the same grouping that holds it back

Invariants:
- A key names one event, with an exception: `waves.message` to an interrupted wave that reviews or merges gives the same interruption a new key
- Event-based keys hold the event's position in the wave's log, so logs must stay append-only; a standstill's key holds its `since` instead, which stays the same from look to look
- A notice's `covers` may hold no key already delivered, else claiming leaves the whole notice out: `undeliveredNotices` drops them
- A wave's task has notices of its own only while the wave is in stage building; in an interrupted wave the interrupted tasks have none, the wave's notice names them
- The tasks a wave's standstill names give no notice of their own, also while the orchestrator is still to be told and no wave notice is out
- In an orchestrated wave a coder's question reaches the supervisor only as an orchestrator note in the wave's log; a note older than the task's present question belongs to an earlier one
- A block after its rounds or at the output limit, a rejection and failed suites of an orchestrated wave await its orchestrator's ruling turn; left standing after it, or after two earlier rulings, they go to the supervisor

Facts:
- A wave that stands still is told only once its view says `stuck`; the notice covers the block notices of the tasks it names
- The end of a milestone starts a turn only for waves without a plan; a plan has its own landing note
- A cancelled wave is told when its cancel carries a detail or ends a milestone of waves without a plan; `waves.cancel` writes no detail; the factory writes one when every task was cancelled
- A blocked group waits up to three minutes, only while another task of its repository is at work
- A task's agent or a wave's reviewer at work is reported silent after 20 minutes without a write, an orchestrator or scout is not; nothing is stopped
- Work without an originating session goes to the given receiver, or to nobody when there is none
- A test a coder repeats slowly without a pass is one notice per due report, only while the coder is at work; in an orchestrated wave the orchestrator is told instead of the supervisor
- A pool message is a notice that starts a turn and asks for no decision; its brief is the pools' text, whole and not scrubbed of paths and ids as other briefs are
- The notice of an orchestrator's question names `factory_message` only when the question came through the pools: the message tool cannot reply to any other
- A wave whose upstream was cancelled or deleted gives one informing notice from its `upstream` note; it asks for no answer, since the wave keeps its work and waits
- A wave whose older-release processes ignore keys of `factory.yaml` gives a notice from its `release` note with the note's whole text; it asks for no answer
- A merged wave's notice takes the user summary of the wave's last `changelog` event; it starts no turn and is never folded, else the user would not get to read it

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/test-streaks.ts`](../pool/test-streaks.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-notices.ts`](../actions/actions-notices.ts.md)
- [`packages/agent-factory/src/actions/actions-planner.ts`](../actions/actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](../actions/namespaces.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](notice-look.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](notified.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Notice`](#interface-Notice) | type | ×11 | ×19 | `brief` is what the agent reads (the message's `content`): at most three lines, a question whole. `text` the whole… | `packages/agent-factory/src/notify/notify.ts:42` |
| [`scoutNoticeKey`](#interface-scoutNoticeKey) | function | ×3 | ×4 | The one key of a scout's report, whoever delivers it. | `packages/agent-factory/src/notify/notify.ts:360-362` |
| [`LookedItems`](#interface-LookedItems) | type | ×1 | ×1 | Items a look read, by the name of the namespace (or other reader) they are for. | `packages/agent-factory/src/notify/notify.ts:52` |
| [`NamespaceNotices`](#interface-NamespaceNotices) | type | ×1 | ×1 | The notices of the namespaces' items, in the namespaces' order: handed in by the actions tier, which owns the… | `packages/agent-factory/src/notify/notify.ts:55` |
| [`NoticeWave`](#interface-NoticeWave) | type | ×1 | ×4 | A wave as notifications judge it: its view and the kinds and times of its log's events. `noticedAt`: when a notice of… | `packages/agent-factory/src/notify/notify.ts:49` |
| [`asksOrchestrator`](#interface-asksOrchestrator) | constant | ×1 | ×1 | Whether the task's open question goes to its wave's orchestrator, not to the supervisor. | `packages/agent-factory/src/notify/notify.ts:276` |
| [`foldedNotices`](#interface-foldedNotices) | function | ×1 | ×1 | One quiet line per plan (null: no plan) for the `folded` notices: how many, the waves and tasks they concern, where the… | `packages/agent-factory/src/notify/notify.ts:480-489` |
| [`groupBlockedTasks`](#interface-groupBlockedTasks) | function | ×1 | ×1 | `pending` (notices not delivered yet) with each group of blocks (`blockGroups`) as one notice naming each task, keyed… | `packages/agent-factory/src/notify/notify.ts:128-135` |
| [`heldBlocksUntil`](#interface-heldBlocksUntil) | function | ×1 | ×1 | When the first window of a group `groupBlockedTasks` holds back ends (epoch ms); null when none is held. | `packages/agent-factory/src/notify/notify.ts:138-141` |
| [`isFoldable`](#interface-isFoldable) | function | ×1 | ×1 | Whether `notice` only informs of a state older than the session's last turn (`lastTurnAt`): it arrives folded. Never… | `packages/agent-factory/src/notify/notify.ts:467-472` |
| [`messageNotice`](#interface-messageNotice) | function | ×1 | ×1 | How a waiting pool message is shown to `session`, its supervisor; the agent reads it as the pools word it, whole. A… | `packages/agent-factory/src/notify/notify.ts:237-240` |
| [`openWork`](#interface-openWork) | function | ×1 | ×2 |  | `packages/agent-factory/src/notify/notify.ts:494-499` |
| [`orchestratorQuestionKey`](#interface-orchestratorQuestionKey) | function | ×1 | ×1 | The notice key of the orchestrator's open own question whose message is `question`; without it, of the newest. | `packages/agent-factory/src/notify/notify.ts:270-273` |
| [`passedOnQuestionKey`](#interface-passedOnQuestionKey) | function | ×1 | ×1 | The notice key of the note that left the task's open question to the supervisor; undefined while none did. | `packages/agent-factory/src/notify/notify.ts:282-285` |
| [`peerNotices`](#interface-peerNotices) | function | ×1 | ×1 | What other sessions' work (`peers`: their tasks and wave files) did that `origin`'s `open` work on the same repository… | `packages/agent-factory/src/notify/notify.ts:506-531` |
| [`pendingNotices`](#interface-pendingNotices) | function | ×1 | ×1 | The notices of the events in `tasks`, `waves` and the items of the namespaces (`looked`, by namespace name: `scouts`,… | `packages/agent-factory/src/notify/notify.ts:394-456` |
| [`reportsStuckTests`](#interface-reportsStuckTests) | constant | ×1 | ×1 | Whether the supervisor hears of the tests the task repeats: its coder is at work, and no orchestrator hears of them… | `packages/agent-factory/src/notify/notify.ts:279` |
| [`taskNotice`](#interface-taskNotice) | function | ×1 | ×1 |  | `packages/agent-factory/src/notify/notify.ts:74-81` |
| [`undeliveredNotices`](#interface-undeliveredNotices) | function | ×1 | ×1 | The notices not `delivered` yet. A standstill may cover a block told before the wave stood still: that key leaves its… | `packages/agent-factory/src/notify/notify.ts:383-386` |
| [`unreadableScoutNotice`](#interface-unreadableScoutNotice) | function | ×1 | ×1 | The end of `origin`'s scout whose view cannot be read, in place of its report; `dir` holds what it left. | `packages/agent-factory/src/notify/notify.ts:365-369` |
| [`waveNotice`](#interface-waveNotice) | function | ×1 | ×1 |  | `packages/agent-factory/src/notify/notify.ts:172-212` |
| [`BLOCK_GROUP_WINDOW_MS`](#interface-BLOCK_GROUP_WINDOW_MS) | constant | ×0 | ×0 | Time in which blocks of one cause reach the supervisor as one notice; the first block's notice waits for it. | `packages/agent-factory/src/notify/notify.ts:84` |
| [`OpenWork`](#interface-OpenWork) | type | ×0 | ×0 | A session's open work: each unfinished task's and wave's repository, target branch and start. | `packages/agent-factory/src/notify/notify.ts:492` |

<a id="interface-Notice"></a>

**`Notice`** · `packages/agent-factory/src/notify/notify.ts:42` · type · ×11 files · ×19 uses

```ts
export type Notice
```

`brief` is what the agent reads (the message's `content`): at most three lines, a question whole. `text` the whole
report as the agent's text and `card` the readable form (`cards.ts`): both for the transcript only, never the model's
context. `needsAnswer`: its task or wave needs attention as `tasks.wait` judges it.
`at` and `plan` (null: no plan): set by the wave and task notices only, a feature's notice is never folded.

<a id="interface-scoutNoticeKey"></a>

**`scoutNoticeKey`** · `packages/agent-factory/src/notify/notify.ts:360-362` · function · ×3 files · ×4 uses

```ts
export function scoutNoticeKey(id: string): string
```

The one key of a scout's report, whoever delivers it.

<a id="interface-LookedItems"></a>

**`LookedItems`** · `packages/agent-factory/src/notify/notify.ts:52` · type · ×1 files · ×1 uses

```ts
export type LookedItems
```

Items a look read, by the name of the namespace (or other reader) they are for.

<a id="interface-NamespaceNotices"></a>

**`NamespaceNotices`** · `packages/agent-factory/src/notify/notify.ts:55` · type · ×1 files · ×1 uses

```ts
export type NamespaceNotices
```

The notices of the namespaces' items, in the namespaces' order: handed in by the actions tier, which owns the namespaces.

<a id="interface-NoticeWave"></a>

**`NoticeWave`** · `packages/agent-factory/src/notify/notify.ts:49` · type · ×1 files · ×4 uses

```ts
export type NoticeWave
```

A wave as notifications judge it: its view and the kinds and times of its log's events. `noticedAt`: when a notice of
it was last sent (epoch ms), absent before the first. `standstillKeys`: `WaveLook.standstillKeys`, absent: only those
of `view.standstill`.

<a id="interface-asksOrchestrator"></a>

**`asksOrchestrator`** · `packages/agent-factory/src/notify/notify.ts:276` · constant · ×1 files · ×1 uses

```ts
export const asksOrchestrator
```

Whether the task's open question goes to its wave's orchestrator, not to the supervisor.

<a id="interface-foldedNotices"></a>

**`foldedNotices`** · `packages/agent-factory/src/notify/notify.ts:480-489` · function · ×1 files · ×1 uses

```ts
export function foldedNotices(origin: string, folded: readonly Notice[]): Notice[]
```

One quiet line per plan (null: no plan) for the `folded` notices: how many, the waves and tasks they concern, where the details are.

<a id="interface-groupBlockedTasks"></a>

**`groupBlockedTasks`** · `packages/agent-factory/src/notify/notify.ts:128-135` · function · ×1 files · ×1 uses

```ts
export function groupBlockedTasks(pending: readonly Notice[], tasks: readonly TaskView[], now: number): Notice[]
```

`pending` (notices not delivered yet) with each group of blocks (`blockGroups`) as one notice naming each task, keyed
by the earliest's and covering the others'. A held group is left out: a look at `heldBlocksUntil` judges it again.

<a id="interface-heldBlocksUntil"></a>

**`heldBlocksUntil`** · `packages/agent-factory/src/notify/notify.ts:138-141` · function · ×1 files · ×1 uses

```ts
export function heldBlocksUntil(pending: readonly Notice[], tasks: readonly TaskView[], now: number): number | null
```

When the first window of a group `groupBlockedTasks` holds back ends (epoch ms); null when none is held.

<a id="interface-isFoldable"></a>

**`isFoldable`** · `packages/agent-factory/src/notify/notify.ts:467-472` · function · ×1 files · ×1 uses

```ts
export function isFoldable(notice: Notice, lastTurnAt: string | null): boolean
```

Whether `notice` only informs of a state older than the session's last turn (`lastTurnAt`): it arrives folded. Never one
with a summary for the user, who would else not get to read it.

<a id="interface-messageNotice"></a>

**`messageNotice`** · `packages/agent-factory/src/notify/notify.ts:237-240` · function · ×1 files · ×1 uses

```ts
export function messageNotice({ message, text, summary, isLateReturn }: PendingMessage, session: string): Notice
```

How a waiting pool message is shown to `session`, its supervisor; the agent reads it as the pools word it, whole. A late return starts no turn.

<a id="interface-openWork"></a>

**`openWork`** · `packages/agent-factory/src/notify/notify.ts:494-499` · function · ×1 files · ×2 uses

```ts
export function openWork(tasks: readonly TaskView[], waves: readonly NoticeWave[]): OpenWork
```

<a id="interface-orchestratorQuestionKey"></a>

**`orchestratorQuestionKey`** · `packages/agent-factory/src/notify/notify.ts:270-273` · function · ×1 files · ×1 uses

```ts
export function orchestratorQuestionKey(waveId: string, events: readonly { kind: string }[], question?: string): string | undefined
```

The notice key of the orchestrator's open own question whose message is `question`; without it, of the newest.

<a id="interface-passedOnQuestionKey"></a>

**`passedOnQuestionKey`** · `packages/agent-factory/src/notify/notify.ts:282-285` · function · ×1 files · ×1 uses

```ts
export function passedOnQuestionKey(waveId: string, task: TaskView, events: readonly WaveEvent[]): string | undefined
```

The notice key of the note that left the task's open question to the supervisor; undefined while none did.

<a id="interface-peerNotices"></a>

**`peerNotices`** · `packages/agent-factory/src/notify/notify.ts:506-531` · function · ×1 files · ×1 uses

```ts
export function peerNotices(origin: string, open: OpenWork, waves: readonly NoticeWave[], peers: { tasks: readonly TaskView[]; waves: readonly WaveFile[] }): Notice[]
```

What other sessions' work (`peers`: their tasks and wave files) did that `origin`'s `open` work on the same
repository should know: a merge into a branch its work targets (after that work began), another session's wave
blocked by `infra`, a contract of its `waves` changed by another session's `contracts.apply`.

<a id="interface-pendingNotices"></a>

**`pendingNotices`** · `packages/agent-factory/src/notify/notify.ts:394-456` · function · ×1 files · ×1 uses

```ts
export function pendingNotices(
  tasks: readonly TaskView[],
  waves: readonly NoticeWave[],
  looked: LookedItems,
  receiver: string | null,
  namespaceNotices: NamespaceNotices,
): Notice[]
```

The notices of the events in `tasks`, `waves` and the items of the namespaces (`looked`, by namespace name: `scouts`,
`gates` the gate proofs, `plans` the ended `hooks.after_land` runs, `landedPlans` the stores of plans that landed: their failed-landing notes, those without a card, need no answer, `stuckTests` the due reports of repeated tests), delivered or not: waves first, then tasks, then
each namespace's by `namespaceNotices`.
`receiver`: the session the notices of origin-less waves and tasks go to (a plan's, contract supervisor-notice-routing); null: they go to nobody.

<a id="interface-reportsStuckTests"></a>

**`reportsStuckTests`** · `packages/agent-factory/src/notify/notify.ts:279` · constant · ×1 files · ×1 uses

```ts
export const reportsStuckTests
```

Whether the supervisor hears of the tests the task repeats: its coder is at work, and no orchestrator hears of them instead.

<a id="interface-taskNotice"></a>

**`taskNotice`** · `packages/agent-factory/src/notify/notify.ts:74-81` · function · ×1 files · ×1 uses

```ts
export function taskNotice(task: TaskView, origin: string): Notice | null
```

<a id="interface-undeliveredNotices"></a>

**`undeliveredNotices`** · `packages/agent-factory/src/notify/notify.ts:383-386` · function · ×1 files · ×1 uses

```ts
export function undeliveredNotices(notices: readonly Notice[], delivered: ReadonlyMap<string, unknown>): Notice[]
```

The notices not `delivered` yet. A standstill may cover a block told before the wave stood still: that key leaves its
`covers`, else `claimSendings` would leave the whole notice out.

<a id="interface-unreadableScoutNotice"></a>

**`unreadableScoutNotice`** · `packages/agent-factory/src/notify/notify.ts:365-369` · function · ×1 files · ×1 uses

```ts
export function unreadableScoutNotice(id: string, dir: string, failure: string, origin: string): Notice
```

The end of `origin`'s scout whose view cannot be read, in place of its report; `dir` holds what it left.

<a id="interface-waveNotice"></a>

**`waveNotice`** · `packages/agent-factory/src/notify/notify.ts:172-212` · function · ×1 files · ×1 uses

```ts
export function waveNotice(
  { view, events }: NoticeWave,
  origin: string,
  interruptedTasks: readonly TaskView[] = [],
  endedMilestone: readonly WaveView[] = [],
  changed?: ReadonlySet<string>,
): Notice | null
```

<a id="interface-BLOCK_GROUP_WINDOW_MS"></a>

**`BLOCK_GROUP_WINDOW_MS`** · `packages/agent-factory/src/notify/notify.ts:84` · constant · ×0 files · ×0 uses

```ts
export const BLOCK_GROUP_WINDOW_MS
```

Time in which blocks of one cause reach the supervisor as one notice; the first block's notice waits for it.

<a id="interface-OpenWork"></a>

**`OpenWork`** · `packages/agent-factory/src/notify/notify.ts:492` · type · ×0 files · ×0 uses

```ts
export type OpenWork
```

A session's open work: each unfinished task's and wave's repository, target branch and start.
