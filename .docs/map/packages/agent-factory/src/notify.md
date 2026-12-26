# `packages/agent-factory/src/notify`

Decides what news of background factory work each supervising session is told, and claims the pool messages sent to it.

A supervisor is the session that starts factory work and then goes on with other things. This directory turns the state of its tasks and waves (groups of tasks built together) into the few messages it needs, such as a question, a block, a merge or a long silence, and makes sure each notice is delivered at most once across sessions, processes and restarts. It also hands a supervisor the pool messages other agents wrote to it.

A look starts when a notifier starts, when it hears a change in the factory's record folders (watched only once a look found work of the session's own), after a factory call of a session without such work, when a notice held back is due, once more shortly after a failed look, and every minute as a safety net; no agent's transcript is watched; notifiers run in the factory's Pi plugin and, for supervisors that are engine threads, in the factory's tool server. `notice-look.ts` gathers the stored work, the planner runs the session started included, and has `notify.ts` and the action namespaces compute the notices that work gives. It then claims the due ones through `notified.ts`, which records each in a log shared by all sessions before it is sent. The claimed notices go back to the notifier, which delivers them and has the claims of those it could not deliver undone, so a later look answers them again; a process that dies in between loses them, but none is sent twice. If the look finds interrupted work whose one automatic retry was not claimed before, it returns the retries and no notices, and the notifier makes them and looks again. When the supervisor later settles something through the `factory` tool, the tool has `decisions.ts` work out which open notice the action answers before it runs, and append the decision to the session's decision log afterwards.

Pool messages take another way through the same look: `supervisor-inbox.ts` finds out which session supervises where a message waits and claims it for the notifier that looks. The claim is void once that process is dead, so a message is repeated rather than lost; after the delivery it is recorded there and confirmed in the pool. When the messages cannot be fetched, the notices go out without them and the look is repeated. Two files write into the pools: after a run of the planner (the agent that sets links between the goals of open plans), `planner-report.ts` posts to each supervising session of the changed plans one message saying what changed, why and how to object; and `older-plan-messages.ts`, called by the tool server's repeated look, posts what processes of an older release stored by plan name and nobody received.

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`decisions.ts`](notify/decisions.ts.md)                     | Logs the decisions of a supervisor and its waves' orchestrators and finds the open notice each one answers. |
| [`notice-look.ts`](notify/notice-look.ts.md)                 | Answers a Pi session's regular check for news: what to tell it, retry, draw and watch. |
| [`notified.ts`](notify/notified.ts.md)                       | Remembers which notices were sent, so none is sent twice, even with several sessions or restarts. |
| [`notify.ts`](notify/notify.ts.md)                           | Decides which events of tasks and waves a supervising session is told about, and how each notice reads. |
| [`older-plan-messages.ts`](notify/older-plan-messages.ts.md) | Takeover of the messages that processes of an older release stored by plan name (`messages.send`): each one no… |
| [`planner-report.ts`](notify/planner-report.ts.md)           | Tells each supervisor of the plans a planner run changed what changed there, why and how to object (contracts… |
| [`supervisor-inbox.ts`](notify/supervisor-inbox.ts.md)       | The pool messages waiting for supervisors (contract pool-inboxes, "Supervisor"): which session gets those of a post… |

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
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Notice`](notify/notify.ts.md#interface-Notice) | type | ×9 | ×15 | `brief` is what the agent reads (the message's `content`): at most three lines, a question whole. `text` the whole… | `packages/agent-factory/src/notify/notify.ts:37` |
| [`Cause`](notify/decisions.ts.md#interface-Cause) | type | ×2 | ×4 | What a decision answers: the notice key it settles, absent when it settles nothing open. | `packages/agent-factory/src/notify/decisions.ts:28` |
| [`ClaimedNotice`](notify/notice-look.ts.md#interface-ClaimedNotice) | type | ×2 | ×8 | A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. `claim`: set for a pool… | `packages/agent-factory/src/notify/notice-look.ts:58` |
| [`appendDecision`](notify/decisions.ts.md#interface-appendDecision) | function | ×2 | ×2 |  | `packages/agent-factory/src/notify/decisions.ts:108-110` |
| [`claimNotices`](notify/notified.ts.md#interface-claimNotices) | function | ×2 | ×2 | `claimSendings` for a caller that never undoes its claim: the claimed notices alone. | `packages/agent-factory/src/notify/notified.ts:65-67` |
| [`scoutNoticeKey`](notify/notify.ts.md#interface-scoutNoticeKey) | function | ×2 | ×2 | The one key of a scout's report, whoever delivers it. | `packages/agent-factory/src/notify/notify.ts:352-354` |
| [`waveCause`](notify/decisions.ts.md#interface-waveCause) | function | ×2 | ×5 | The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision). | `packages/agent-factory/src/notify/decisions.ts:72-77` |
| [`LookedItems`](notify/notify.ts.md#interface-LookedItems) | type | ×1 | ×1 | Items a look read, by the name of the namespace (or other reader) they are for. | `packages/agent-factory/src/notify/notify.ts:46` |
| [`NamespaceNotices`](notify/notify.ts.md#interface-NamespaceNotices) | type | ×1 | ×1 | The notices of the namespaces' items, in the namespaces' order: handed in by the actions tier, which owns the… | `packages/agent-factory/src/notify/notify.ts:49` |
| [`OnBehalf`](notify/decisions.ts.md#interface-OnBehalf) | type | ×1 | ×2 | A decision taken on the owner's behalf: what was decided, the option rejected, the record id it belongs to. | `packages/agent-factory/src/notify/decisions.ts:31` |
| [`contractCause`](notify/decisions.ts.md#interface-contractCause) | function | ×1 | ×1 | The latest rejection or block among the waves of `plan` that list the contract `name`. | `packages/agent-factory/src/notify/decisions.ts:86-97` |
| [`isBeingDeliveredTo`](notify/supervisor-inbox.ts.md#interface-isBeingDeliveredTo) | function | ×1 | ×1 | Whether a live process is delivering a message to `session`, from whichever post. | `packages/agent-factory/src/notify/supervisor-inbox.ts:59-62` |
| [`lookNotices`](notify/notice-look.ts.md#interface-lookNotices) | function | ×1 | ×1 | `notices.pending`: what is due to a session claimed, with what the plugin draws and watches. | `packages/agent-factory/src/notify/notice-look.ts:208-274` |
| [`markMessageFor`](notify/supervisor-inbox.ts.md#interface-markMessageFor) | function | ×1 | ×1 | Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it. | `packages/agent-factory/src/notify/supervisor-inbox.ts:73-75` |
| [`messageMark`](notify/supervisor-inbox.ts.md#interface-messageMark) | constant | ×1 | ×1 | The name of the session's marker in `messageMarksDir`. | `packages/agent-factory/src/notify/supervisor-inbox.ts:70` |
| [`messageMarksDir`](notify/supervisor-inbox.ts.md#interface-messageMarksDir) | function | ×1 | ×1 | Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers. | `packages/agent-factory/src/notify/supervisor-inbox.ts:65-67` |
| [`orchestratorQuestionCause`](notify/decisions.ts.md#interface-orchestratorQuestionCause) | function | ×1 | ×1 | The cause of `waves.message` on wave `id`: the orchestrator's open question. | `packages/agent-factory/src/notify/decisions.ts:80-83` |
| [`readDecisions`](notify/decisions.ts.md#interface-readDecisions) | function | ×1 | ×1 | The decisions of `origin` in the order they were taken; none without a log. | `packages/agent-factory/src/notify/decisions.ts:113-122` |
| [`recordDeliveredMessages`](notify/supervisor-inbox.ts.md#interface-recordDeliveredMessages) | function | ×1 | ×1 | Records that the messages of `claims` reached their session, then confirms them. | `packages/agent-factory/src/notify/supervisor-inbox.ts:137-146` |
| [`releaseMessages`](notify/supervisor-inbox.ts.md#interface-releaseMessages) | function | ×1 | ×1 | Gives back the claims of messages that reached nobody: any look may claim them again. | `packages/agent-factory/src/notify/supervisor-inbox.ts:156-162` |
| [`releaseSendings`](notify/notified.ts.md#interface-releaseSendings) | function | ×1 | ×1 | Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped. | `packages/agent-factory/src/notify/notified.ts:70-73` |
| [`reportPlannerChanges`](notify/planner-report.ts.md#interface-reportPlannerChanges) | function | ×1 | ×1 | Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the… | `packages/agent-factory/src/notify/planner-report.ts:157-177` |
| [`sessionOfPost`](notify/supervisor-inbox.ts.md#interface-sessionOfPost) | function | ×1 | ×2 | The session that gets the messages of a supervisor's post now; null: nobody supervises there. | `packages/agent-factory/src/notify/supervisor-inbox.ts:86-88` |
| [`takeOverOlderPlanMessages`](notify/older-plan-messages.ts.md#interface-takeOverOlderPlanMessages) | function | ×1 | ×1 | Posts what waits in the older files. A repository that fails goes to `onError`; its messages come with the next call. | `packages/agent-factory/src/notify/older-plan-messages.ts:122-131` |
| [`taskCause`](notify/decisions.ts.md#interface-taskCause) | function | ×1 | ×4 | The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a… | `packages/agent-factory/src/notify/decisions.ts:63-69` |
| [`waitingPosts`](notify/supervisor-inbox.ts.md#interface-waitingPosts) | function | ×1 | ×2 | The posts of known form with undelivered messages. | `packages/agent-factory/src/notify/supervisor-inbox.ts:78-83` |

**`Notice`** · `packages/agent-factory/src/notify/notify.ts:37` · type · ×9 files · ×15 uses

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

**`ClaimedNotice`** · `packages/agent-factory/src/notify/notice-look.ts:58` · type · ×2 files · ×8 uses

```ts
export type ClaimedNotice
```

A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. `claim`: set for a pool
message only, the claim `notices.delivered` or `notices.release` takes; its key is unique to the message.

**`appendDecision`** · `packages/agent-factory/src/notify/decisions.ts:108-110` · function · ×2 files · ×2 uses

```ts
export async function appendDecision(origin: string, card: FactoryCard, onBehalf?: OnBehalf): Promise<void>
```

**`claimNotices`** · `packages/agent-factory/src/notify/notified.ts:65-67` · function · ×2 files · ×2 uses

```ts
export async function claimNotices<N extends Claimable>(notices: readonly N[]): Promise<N[]>
```

`claimSendings` for a caller that never undoes its claim: the claimed notices alone.

**`scoutNoticeKey`** · `packages/agent-factory/src/notify/notify.ts:352-354` · function · ×2 files · ×2 uses

```ts
export function scoutNoticeKey(id: string): string
```

The one key of a scout's report, whoever delivers it.

**`waveCause`** · `packages/agent-factory/src/notify/decisions.ts:72-77` · function · ×2 files · ×5 uses

```ts
export async function waveCause(id: string, stages?: readonly WaveStage[]): Promise<Cause | null>
```

The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision).

**`LookedItems`** · `packages/agent-factory/src/notify/notify.ts:46` · type · ×1 files · ×1 uses

```ts
export type LookedItems
```

Items a look read, by the name of the namespace (or other reader) they are for.

**`NamespaceNotices`** · `packages/agent-factory/src/notify/notify.ts:49` · type · ×1 files · ×1 uses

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

**`isBeingDeliveredTo`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:59-62` · function · ×1 files · ×1 uses

```ts
export async function isBeingDeliveredTo(session: string): Promise<boolean>
```

Whether a live process is delivering a message to `session`, from whichever post.

**`lookNotices`** · `packages/agent-factory/src/notify/notice-look.ts:208-274` · function · ×1 files · ×1 uses

```ts
export async function lookNotices(request: LookRequest, namespaceNotices: NamespaceNotices): Promise<NoticeLook>
```

`notices.pending`: what is due to a session claimed, with what the plugin draws and watches.

**`markMessageFor`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:73-75` · function · ×1 files · ×1 uses

```ts
export async function markMessageFor(session: string): Promise<void>
```

Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it.

**`messageMark`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:70` · constant · ×1 files · ×1 uses

```ts
export const messageMark
```

The name of the session's marker in `messageMarksDir`.

**`messageMarksDir`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function messageMarksDir(): string
```

Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers.

**`orchestratorQuestionCause`** · `packages/agent-factory/src/notify/decisions.ts:80-83` · function · ×1 files · ×1 uses

```ts
export async function orchestratorQuestionCause(id: string): Promise<Cause>
```

The cause of `waves.message` on wave `id`: the orchestrator's open question.

**`readDecisions`** · `packages/agent-factory/src/notify/decisions.ts:113-122` · function · ×1 files · ×1 uses

```ts
export async function readDecisions(origin: string): Promise<DecisionEntry[]>
```

The decisions of `origin` in the order they were taken; none without a log.

**`recordDeliveredMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:137-146` · function · ×1 files · ×1 uses

```ts
export async function recordDeliveredMessages(claims: readonly string[]): Promise<void>
```

Records that the messages of `claims` reached their session, then confirms them.

**`releaseMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:156-162` · function · ×1 files · ×1 uses

```ts
export async function releaseMessages(claims: readonly string[]): Promise<void>
```

Gives back the claims of messages that reached nobody: any look may claim them again.

**`releaseSendings`** · `packages/agent-factory/src/notify/notified.ts:70-73` · function · ×1 files · ×1 uses

```ts
export async function releaseSendings(sendings: readonly string[]): Promise<void>
```

Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped.

**`reportPlannerChanges`** · `packages/agent-factory/src/notify/planner-report.ts:157-177` · function · ×1 files · ×1 uses

```ts
export async function reportPlannerChanges(repo: string, run: string, log: (text: string) => void): Promise<void>
```

Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the runner's log.

**`sessionOfPost`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:86-88` · function · ×1 files · ×2 uses

```ts
export async function sessionOfPost(post: SupervisorPost): Promise<string | null>
```

The session that gets the messages of a supervisor's post now; null: nobody supervises there.

**`takeOverOlderPlanMessages`** · `packages/agent-factory/src/notify/older-plan-messages.ts:122-131` · function · ×1 files · ×1 uses

```ts
export async function takeOverOlderPlanMessages(onError: (error: unknown) => void): Promise<void>
```

Posts what waits in the older files. A repository that fails goes to `onError`; its messages come with the next call.

**`taskCause`** · `packages/agent-factory/src/notify/decisions.ts:63-69` · function · ×1 files · ×4 uses

```ts
export async function taskCause(id: string, asked = false): Promise<Cause | null>
```

The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a
decision). A wave's pending task (no record yet) answers its wave's notice.

**`waitingPosts`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:78-83` · function · ×1 files · ×2 uses

```ts
export async function waitingPosts(): Promise<WaitingPost[]>
```

The posts of known form with undelivered messages.
