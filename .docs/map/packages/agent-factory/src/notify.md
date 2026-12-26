# `packages/agent-factory/src/notify`

Decides what news of background factory work each supervising session is told, and keeps messages sent to supervisors.

A supervisor is the session that starts factory work and then goes on with other things. This directory turns the state of its tasks and waves (groups of tasks built together) into the few messages it needs, such as a question, a block, a merge or a long silence, and makes sure each notice is delivered at most once across sessions, processes and restarts. It also stores what supervisors, architects and the planner write to the supervisor of a plan or to the planner of a repository, so that such a message outlives every process.

A look starts when a notifier starts, when it hears a change in the factory's record folders (watched only once a look found work of the session's own), after a factory call of a session without such work, when a notice held back is due, once more shortly after a failed look, and every minute as a safety net; no agent's transcript is watched; notifiers run in the factory's Pi plugin and, for supervisors that are engine threads, in the factory's tool server. `notice-look.ts` gathers the stored work, the planner runs the session started included, and has `notify.ts` and the action namespaces compute the notices that work gives. It then claims the due ones through `notified.ts`, which records each in a log shared by all sessions before it is sent. The claimed notices go back to the notifier, which delivers them and has the claims of those it could not deliver undone, so a later look answers them again; a process that dies in between loses them, but none is sent twice. If the look finds interrupted work whose one automatic retry was not claimed before, it returns the retries and no notices, and the notifier makes them and looks again. When the supervisor later settles something through the `factory` tool, the tool has `decisions.ts` work out which open notice the action answers before it runs, and append the decision to the session's decision log afterwards. `plan-messages.ts` keeps one append-only message log per repository, answers which undelivered messages are due to which session and what waits for the planner, and counts a message as delivered once its key is claimed through `notified.ts`. After a run of the planner (the agent that sets links between the goals of open plans), `planner-report.ts` sends each plan the run changed one such message saying what changed, why and how to object.

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`decisions.ts`](notify/decisions.ts.md)           | Logs the decisions of a supervisor and its waves' orchestrators and finds the open notice each one answers. |
| [`notice-look.ts`](notify/notice-look.ts.md)       | Answers a Pi session's regular check for news: what to tell it, retry, draw and watch. |
| [`notified.ts`](notify/notified.ts.md)             | Remembers which notices were sent, so none is sent twice, even with several sessions or restarts. |
| [`notify.ts`](notify/notify.ts.md)                 | Decides which events of tasks and waves a supervising session is told about, and how each notice reads. |
| [`plan-messages.ts`](notify/plan-messages.ts.md)   | Durable messages to the supervisor of a plan and to a repository's planner (contract plan-messages): what is stored,… |
| [`planner-report.ts`](notify/planner-report.ts.md) | Tells the supervisor of each plan a planner run changed what changed there, why and how to object (contract… |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/wave-graph/`](wave-graph.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Notice`](notify/notify.ts.md#interface-Notice) | type | ×10 | ×15 | `brief` is what the agent reads (the message's `content`): at most three lines, a question whole. `text` the whole… | `packages/agent-factory/src/notify/notify.ts:36` |
| [`Cause`](notify/decisions.ts.md#interface-Cause) | type | ×2 | ×4 | What a decision answers: the notice key it settles, absent when it settles nothing open. | `packages/agent-factory/src/notify/decisions.ts:28` |
| [`PlanMessage`](notify/plan-messages.ts.md#interface-PlanMessage) | type | ×2 | ×5 |  | `packages/agent-factory/src/notify/plan-messages.ts:31-39` |
| [`appendDecision`](notify/decisions.ts.md#interface-appendDecision) | function | ×2 | ×2 |  | `packages/agent-factory/src/notify/decisions.ts:108-110` |
| [`claimNotices`](notify/notified.ts.md#interface-claimNotices) | function | ×2 | ×2 | `claimSendings` for a caller that never undoes its claim: the claimed notices alone. | `packages/agent-factory/src/notify/notified.ts:65-67` |
| [`scoutNoticeKey`](notify/notify.ts.md#interface-scoutNoticeKey) | function | ×2 | ×2 | The one key of a scout's report, whoever delivers it. | `packages/agent-factory/src/notify/notify.ts:358-360` |
| [`waveCause`](notify/decisions.ts.md#interface-waveCause) | function | ×2 | ×5 | The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision). | `packages/agent-factory/src/notify/decisions.ts:72-77` |
| [`ClaimedNotice`](notify/notice-look.ts.md#interface-ClaimedNotice) | type | ×1 | ×3 | A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. | `packages/agent-factory/src/notify/notice-look.ts:55` |
| [`LookedItems`](notify/notify.ts.md#interface-LookedItems) | type | ×1 | ×1 | Items a look read, by the name of the namespace (or other reader) they are for. | `packages/agent-factory/src/notify/notify.ts:45` |
| [`MessageSenderParty`](notify/plan-messages.ts.md#interface-MessageSenderParty) | type | ×1 | ×2 | Who can send. | `packages/agent-factory/src/notify/plan-messages.ts:27-30` |
| [`NamespaceNotices`](notify/notify.ts.md#interface-NamespaceNotices) | type | ×1 | ×1 | The notices of the namespaces' items, in the namespaces' order: handed in by the actions tier, which owns the… | `packages/agent-factory/src/notify/notify.ts:48` |
| [`OnBehalf`](notify/decisions.ts.md#interface-OnBehalf) | type | ×1 | ×2 | A decision taken on the owner's behalf: what was decided, the option rejected, the record id it belongs to. | `packages/agent-factory/src/notify/decisions.ts:31` |
| [`contractCause`](notify/decisions.ts.md#interface-contractCause) | function | ×1 | ×1 | The latest rejection or block among the waves of `plan` that list the contract `name`. | `packages/agent-factory/src/notify/decisions.ts:86-97` |
| [`duePlanMessages`](notify/plan-messages.ts.md#interface-duePlanMessages) | function | ×1 | ×1 | The messages to plans of every repository whose key is not in `delivered`, oldest first. A repository that cannot be… | `packages/agent-factory/src/notify/plan-messages.ts:224-233` |
| [`lookNotices`](notify/notice-look.ts.md#interface-lookNotices) | function | ×1 | ×1 | `notices.pending`: what is due to a session claimed, with what the plugin draws and watches. | `packages/agent-factory/src/notify/notice-look.ts:196-258` |
| [`messagesDir`](notify/plan-messages.ts.md#interface-messagesDir) | function | ×1 | ×2 |  | `packages/agent-factory/src/notify/plan-messages.ts:63-65` |
| [`newestLivePlanId`](notify/plan-messages.ts.md#interface-newestLivePlanId) | function | ×1 | ×1 | The last of `planIds` that is live; null when none is. Judges no plan for an empty list. | `packages/agent-factory/src/notify/plan-messages.ts:124-128` |
| [`orchestratorQuestionCause`](notify/decisions.ts.md#interface-orchestratorQuestionCause) | function | ×1 | ×1 | The cause of `waves.message` on wave `id`: the orchestrator's open question. | `packages/agent-factory/src/notify/decisions.ts:80-83` |
| [`plannerInbox`](notify/plan-messages.ts.md#interface-plannerInbox) | function | ×1 | ×1 | The planner's messages not delivered yet, oldest first. Changes nothing. | `packages/agent-factory/src/notify/plan-messages.ts:236-239` |
| [`readDecisions`](notify/decisions.ts.md#interface-readDecisions) | function | ×1 | ×1 | The decisions of `origin` in the order they were taken; none without a log. | `packages/agent-factory/src/notify/decisions.ts:113-122` |
| [`readDelivered`](notify/notified.ts.md#interface-readDelivered) | function | ×1 | ×1 |  | `packages/agent-factory/src/notify/notified.ts:27-35` |
| [`readPlanMessages`](notify/plan-messages.ts.md#interface-readPlanMessages) | function | ×1 | ×1 | Every message of the repository, oldest first. | `packages/agent-factory/src/notify/plan-messages.ts:85-88` |
| [`releaseSendings`](notify/notified.ts.md#interface-releaseSendings) | function | ×1 | ×1 | Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped. | `packages/agent-factory/src/notify/notified.ts:70-73` |
| [`reportPlannerChanges`](notify/planner-report.ts.md#interface-reportPlannerChanges) | function | ×1 | ×1 | Tells the supervisor of each plan that run `run` changed what changed there and why; none changed: tells nobody. `log`:… | `packages/agent-factory/src/notify/planner-report.ts:140-148` |
| [`resolveRecipient`](notify/plan-messages.ts.md#interface-resolveRecipient) | function | ×1 | ×1 | The recipient `to` names in the repository's brainstorm: `planner`, a plan record's id or the name of a live plan. | `packages/agent-factory/src/notify/plan-messages.ts:141-153` |
| [`sendPlanMessage`](notify/plan-messages.ts.md#interface-sendPlanMessage) | function | ×1 | ×1 | Stores a message of the brainstorm of the primary checkout `repo`; after an error nothing is stored. | `packages/agent-factory/src/notify/plan-messages.ts:164-175` |
| [`supervisedPlanIds`](notify/plan-messages.ts.md#interface-supervisedPlanIds) | function | ×1 | ×2 | The ids of the plans `session` supervises, in the order they were added. | `packages/agent-factory/src/notify/plan-messages.ts:118-121` |
| [`takePlannerMessages`](notify/plan-messages.ts.md#interface-takePlannerMessages) | function | ×1 | ×1 | Marks the planner's messages `ids` as delivered; ids delivered already are skipped. | `packages/agent-factory/src/notify/plan-messages.ts:242-246` |
| [`taskCause`](notify/decisions.ts.md#interface-taskCause) | function | ×1 | ×4 | The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a… | `packages/agent-factory/src/notify/decisions.ts:63-69` |

**`Notice`** · `packages/agent-factory/src/notify/notify.ts:36` · type · ×10 files · ×15 uses

```ts
export type Notice
```

`brief` is what the agent reads (the message's `content`): at most three lines, a question whole. `text` the whole
report as the agent's text and `card` the readable form (`cards.ts`): both for the transcript only, never the model's
context. `needsAnswer`: its task or wave needs attention as `tasks.wait` judges it.
`at` and `plan` (null: no plan): set by the wave and task notices only, a feature's notice is never folded.

**`Cause`** · `packages/agent-factory/src/notify/decisions.ts:28` · type · ×2 files · ×4 uses

```ts
export type Cause
```

What a decision answers: the notice key it settles, absent when it settles nothing open.

**`PlanMessage`** · `packages/agent-factory/src/notify/plan-messages.ts:31-39` · type · ×2 files · ×5 uses

```ts
export type PlanMessage
```

**`appendDecision`** · `packages/agent-factory/src/notify/decisions.ts:108-110` · function · ×2 files · ×2 uses

```ts
export async function appendDecision(origin: string, card: FactoryCard, onBehalf?: OnBehalf): Promise<void>
```

**`claimNotices`** · `packages/agent-factory/src/notify/notified.ts:65-67` · function · ×2 files · ×2 uses

```ts
export async function claimNotices<N extends Claimable>(notices: readonly N[]): Promise<N[]>
```

`claimSendings` for a caller that never undoes its claim: the claimed notices alone.

**`scoutNoticeKey`** · `packages/agent-factory/src/notify/notify.ts:358-360` · function · ×2 files · ×2 uses

```ts
export function scoutNoticeKey(id: string): string
```

The one key of a scout's report, whoever delivers it.

**`waveCause`** · `packages/agent-factory/src/notify/decisions.ts:72-77` · function · ×2 files · ×5 uses

```ts
export async function waveCause(id: string, stages?: readonly WaveStage[]): Promise<Cause | null>
```

The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision).

**`ClaimedNotice`** · `packages/agent-factory/src/notify/notice-look.ts:55` · type · ×1 files · ×3 uses

```ts
export type ClaimedNotice
```

A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes.

**`LookedItems`** · `packages/agent-factory/src/notify/notify.ts:45` · type · ×1 files · ×1 uses

```ts
export type LookedItems
```

Items a look read, by the name of the namespace (or other reader) they are for.

**`MessageSenderParty`** · `packages/agent-factory/src/notify/plan-messages.ts:27-30` · type · ×1 files · ×2 uses

```ts
export type MessageSenderParty
```

Who can send.

**`NamespaceNotices`** · `packages/agent-factory/src/notify/notify.ts:48` · type · ×1 files · ×1 uses

```ts
export type NamespaceNotices
```

The notices of the namespaces' items, in the namespaces' order: handed in by the actions tier, which owns the namespaces.

**`OnBehalf`** · `packages/agent-factory/src/notify/decisions.ts:31` · type · ×1 files · ×2 uses

```ts
export type OnBehalf
```

A decision taken on the owner's behalf: what was decided, the option rejected, the record id it belongs to.

**`contractCause`** · `packages/agent-factory/src/notify/decisions.ts:86-97` · function · ×1 files · ×1 uses

```ts
export async function contractCause(plan: string, name: string): Promise<Cause>
```

The latest rejection or block among the waves of `plan` that list the contract `name`.

**`duePlanMessages`** · `packages/agent-factory/src/notify/plan-messages.ts:224-233` · function · ×1 files · ×1 uses

```ts
export async function duePlanMessages(delivered: ReadonlyMap<string, Sending>, onError: (error: unknown) => void): Promise<DuePlanMessage[]>
```

The messages to plans of every repository whose key is not in `delivered`, oldest first. A repository that cannot be
read goes to `onError` and its messages stay due; an `onError` that throws fails the call.

**`lookNotices`** · `packages/agent-factory/src/notify/notice-look.ts:196-258` · function · ×1 files · ×1 uses

```ts
export async function lookNotices(request: LookRequest, namespaceNotices: NamespaceNotices): Promise<NoticeLook>
```

`notices.pending`: what is due to a session claimed, with what the plugin draws and watches.

**`messagesDir`** · `packages/agent-factory/src/notify/plan-messages.ts:63-65` · function · ×1 files · ×2 uses

```ts
export function messagesDir(): string
```

**`newestLivePlanId`** · `packages/agent-factory/src/notify/plan-messages.ts:124-128` · function · ×1 files · ×1 uses

```ts
export async function newestLivePlanId(brainstorm: Brainstorm, planIds: readonly string[]): Promise<string | null>
```

The last of `planIds` that is live; null when none is. Judges no plan for an empty list.

**`orchestratorQuestionCause`** · `packages/agent-factory/src/notify/decisions.ts:80-83` · function · ×1 files · ×1 uses

```ts
export async function orchestratorQuestionCause(id: string): Promise<Cause>
```

The cause of `waves.message` on wave `id`: the orchestrator's open question.

**`plannerInbox`** · `packages/agent-factory/src/notify/plan-messages.ts:236-239` · function · ×1 files · ×1 uses

```ts
export async function plannerInbox(repo: string): Promise<PlanMessage[]>
```

The planner's messages not delivered yet, oldest first. Changes nothing.

**`readDecisions`** · `packages/agent-factory/src/notify/decisions.ts:113-122` · function · ×1 files · ×1 uses

```ts
export async function readDecisions(origin: string): Promise<DecisionEntry[]>
```

The decisions of `origin` in the order they were taken; none without a log.

**`readDelivered`** · `packages/agent-factory/src/notify/notified.ts:27-35` · function · ×1 files · ×1 uses

```ts
export async function readDelivered(): Promise<Map<string, Sending>>
```

**`readPlanMessages`** · `packages/agent-factory/src/notify/plan-messages.ts:85-88` · function · ×1 files · ×1 uses

```ts
export async function readPlanMessages(repo: string): Promise<PlanMessage[]>
```

Every message of the repository, oldest first.

**`releaseSendings`** · `packages/agent-factory/src/notify/notified.ts:70-73` · function · ×1 files · ×1 uses

```ts
export async function releaseSendings(sendings: readonly string[]): Promise<void>
```

Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped.

**`reportPlannerChanges`** · `packages/agent-factory/src/notify/planner-report.ts:140-148` · function · ×1 files · ×1 uses

```ts
export async function reportPlannerChanges(repo: string, run: string, log: (text: string) => void): Promise<void>
```

Tells the supervisor of each plan that run `run` changed what changed there and why; none changed: tells nobody. `log`: the runner's log.

**`resolveRecipient`** · `packages/agent-factory/src/notify/plan-messages.ts:141-153` · function · ×1 files · ×1 uses

```ts
export async function resolveRecipient(repo: string, to: string): Promise<MessageRecipient>
```

The recipient `to` names in the repository's brainstorm: `planner`, a plan record's id or the name of a live plan.

**`sendPlanMessage`** · `packages/agent-factory/src/notify/plan-messages.ts:164-175` · function · ×1 files · ×1 uses

```ts
export async function sendPlanMessage(message: { repo: string; from: MessageSenderParty; to: MessageRecipient; text: string }): Promise<{ id: string }>
```

Stores a message of the brainstorm of the primary checkout `repo`; after an error nothing is stored.

**`supervisedPlanIds`** · `packages/agent-factory/src/notify/plan-messages.ts:118-121` · function · ×1 files · ×2 uses

```ts
export async function supervisedPlanIds(brainstorm: Brainstorm, session: string): Promise<string[]>
```

The ids of the plans `session` supervises, in the order they were added.

**`takePlannerMessages`** · `packages/agent-factory/src/notify/plan-messages.ts:242-246` · function · ×1 files · ×1 uses

```ts
export async function takePlannerMessages(repo: string, ids: readonly string[]): Promise<void>
```

Marks the planner's messages `ids` as delivered; ids delivered already are skipped.

**`taskCause`** · `packages/agent-factory/src/notify/decisions.ts:63-69` · function · ×1 files · ×4 uses

```ts
export async function taskCause(id: string, asked = false): Promise<Cause | null>
```

The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a
decision). A wave's pending task (no record yet) answers its wave's notice.
