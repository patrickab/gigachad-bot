# `packages/agent-factory/src/notify`

Decides what news of background factory work each supervising session is told, and ties its decisions to that news.

A supervisor is the session that starts factory work and then goes on with other things. This directory turns the state of its tasks and waves (groups of tasks built together) into the few messages it needs, such as a question, a block, a merge or a long silence, and makes sure each notice is delivered at most once across sessions, processes and restarts.

A look starts when a notifier starts, once a minute, and when it sees that something may have changed; notifiers run in the factory's Pi plugin and, for supervisors that are engine threads, in the factory's tool server. `notice-look.ts` gathers the stored work and has `notify.ts` compute the notices that work gives. It then claims the due ones through `notified.ts`, which records each in a log shared by all sessions before it is sent. The claimed notices go back to the notifier, which delivers them and has the claims of those it could not deliver undone, so a later look answers them again; a process that dies in between loses them, but none is sent twice. If the look finds interrupted work whose one automatic retry was not claimed before, it returns the retries and no notices, and the notifier makes them and looks again. When the supervisor later settles something through the `factory` tool, the tool has `decisions.ts` work out which open notice the action answers before it runs, and append the decision to the session's decision log afterwards.

## Boundaries

- The notice rules in `notify.ts` do no I/O: the look reads the state and claims, a notifier in the Pi plugin or the tool server delivers
- Notices of other areas, such as scouts and gate proofs, are handed in by the actions tier through a function; the rules do not compute them
- Notice keys are computed by the notification rules, for retries by the look and for other areas by the actions tier; the decision log uses the keys of the rules and never rebuilds them
- gigachad-bot reads the stored decisions through the action `decisions.list`, which hands on their cards as stored, so the shape of a stored decision changes only by additions

## Where to change

- Tell supervisors about a new kind of event, or change the wording or timing of a notice: `packages/agent-factory/src/notify/notify.ts`
- Change the format of a notice's key: `packages/agent-factory/src/notify/notice-look.ts`, `packages/agent-factory/src/notify/notify.ts`
- Change how interrupted work is retried automatically: `packages/agent-factory/src/notify/notice-look.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                         | Description |
| -------------------------------------------- | --- |
| [`decisions.ts`](notify/decisions.ts.md)     | Logs the decisions of a supervisor and its waves' orchestrators and finds the open notice each one answers. |
| [`notice-look.ts`](notify/notice-look.ts.md) | Answers a Pi session's regular check for news: what to tell it, retry, draw and watch. |
| [`notified.ts`](notify/notified.ts.md)       | Remembers which notices were sent, so none is sent twice, even with several sessions or restarts. |
| [`notify.ts`](notify/notify.ts.md)           | Decides which events of tasks and waves a supervising session is told about, and how each notice reads. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Notice`](notify/notify.ts.md#interface-Notice) | type | ×9 | ×14 | `brief` is what the agent reads (the message's `content`): at most three lines, a question whole. `text` the whole… | `packages/agent-factory/src/notify/notify.ts:32` |
| [`Cause`](notify/decisions.ts.md#interface-Cause) | type | ×2 | ×4 | What a decision answers: the notice key it settles, absent when it settles nothing open. | `packages/agent-factory/src/notify/decisions.ts:28` |
| [`appendDecision`](notify/decisions.ts.md#interface-appendDecision) | function | ×2 | ×2 |  | `packages/agent-factory/src/notify/decisions.ts:108-110` |
| [`claimNotices`](notify/notified.ts.md#interface-claimNotices) | function | ×2 | ×2 | `claimSendings` for a caller that never undoes its claim: the claimed notices alone. | `packages/agent-factory/src/notify/notified.ts:65-67` |
| [`scoutNoticeKey`](notify/notify.ts.md#interface-scoutNoticeKey) | function | ×2 | ×2 | The one key of a scout's report, whoever delivers it. | `packages/agent-factory/src/notify/notify.ts:307-309` |
| [`waveCause`](notify/decisions.ts.md#interface-waveCause) | function | ×2 | ×5 | The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision). | `packages/agent-factory/src/notify/decisions.ts:72-77` |
| [`ClaimedNotice`](notify/notice-look.ts.md#interface-ClaimedNotice) | type | ×1 | ×3 | A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. | `packages/agent-factory/src/notify/notice-look.ts:38` |
| [`LookedItems`](notify/notify.ts.md#interface-LookedItems) | type | ×1 | ×1 | Items a look read, by the name of the namespace (or other reader) they are for. | `packages/agent-factory/src/notify/notify.ts:41` |
| [`NamespaceNotices`](notify/notify.ts.md#interface-NamespaceNotices) | type | ×1 | ×1 | The notices of the namespaces' items, in the namespaces' order: handed in by the actions tier, which owns the… | `packages/agent-factory/src/notify/notify.ts:44` |
| [`OnBehalf`](notify/decisions.ts.md#interface-OnBehalf) | type | ×1 | ×2 | A decision taken on the owner's behalf: what was decided, the option rejected, the record id it belongs to. | `packages/agent-factory/src/notify/decisions.ts:31` |
| [`contractCause`](notify/decisions.ts.md#interface-contractCause) | function | ×1 | ×1 | The latest rejection or block among the waves of `plan` that list the contract `name`. | `packages/agent-factory/src/notify/decisions.ts:86-97` |
| [`lookNotices`](notify/notice-look.ts.md#interface-lookNotices) | function | ×1 | ×1 | `notices.pending`: what is due to a session claimed, with what the plugin draws and watches. | `packages/agent-factory/src/notify/notice-look.ts:142-187` |
| [`orchestratorQuestionCause`](notify/decisions.ts.md#interface-orchestratorQuestionCause) | function | ×1 | ×1 | The cause of `waves.message` on wave `id`: the orchestrator's open question. | `packages/agent-factory/src/notify/decisions.ts:80-83` |
| [`readDecisions`](notify/decisions.ts.md#interface-readDecisions) | function | ×1 | ×1 | The decisions of `origin` in the order they were taken; none without a log. | `packages/agent-factory/src/notify/decisions.ts:113-122` |
| [`releaseSendings`](notify/notified.ts.md#interface-releaseSendings) | function | ×1 | ×1 | Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped. | `packages/agent-factory/src/notify/notified.ts:70-73` |
| [`taskCause`](notify/decisions.ts.md#interface-taskCause) | function | ×1 | ×4 | The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a… | `packages/agent-factory/src/notify/decisions.ts:63-69` |

**`Notice`** · `packages/agent-factory/src/notify/notify.ts:32` · type · ×9 files · ×14 uses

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

**`appendDecision`** · `packages/agent-factory/src/notify/decisions.ts:108-110` · function · ×2 files · ×2 uses

```ts
export async function appendDecision(origin: string, card: FactoryCard, onBehalf?: OnBehalf): Promise<void>
```

**`claimNotices`** · `packages/agent-factory/src/notify/notified.ts:65-67` · function · ×2 files · ×2 uses

```ts
export async function claimNotices<N extends Claimable>(notices: readonly N[]): Promise<N[]>
```

`claimSendings` for a caller that never undoes its claim: the claimed notices alone.

**`scoutNoticeKey`** · `packages/agent-factory/src/notify/notify.ts:307-309` · function · ×2 files · ×2 uses

```ts
export function scoutNoticeKey(id: string): string
```

The one key of a scout's report, whoever delivers it.

**`waveCause`** · `packages/agent-factory/src/notify/decisions.ts:72-77` · function · ×2 files · ×5 uses

```ts
export async function waveCause(id: string, stages?: readonly WaveStage[]): Promise<Cause | null>
```

The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision).

**`ClaimedNotice`** · `packages/agent-factory/src/notify/notice-look.ts:38` · type · ×1 files · ×3 uses

```ts
export type ClaimedNotice
```

A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes.

**`LookedItems`** · `packages/agent-factory/src/notify/notify.ts:41` · type · ×1 files · ×1 uses

```ts
export type LookedItems
```

Items a look read, by the name of the namespace (or other reader) they are for.

**`NamespaceNotices`** · `packages/agent-factory/src/notify/notify.ts:44` · type · ×1 files · ×1 uses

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

**`lookNotices`** · `packages/agent-factory/src/notify/notice-look.ts:142-187` · function · ×1 files · ×1 uses

```ts
export async function lookNotices(request: LookRequest, namespaceNotices: NamespaceNotices): Promise<NoticeLook>
```

`notices.pending`: what is due to a session claimed, with what the plugin draws and watches.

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

**`releaseSendings`** · `packages/agent-factory/src/notify/notified.ts:70-73` · function · ×1 files · ×1 uses

```ts
export async function releaseSendings(sendings: readonly string[]): Promise<void>
```

Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped.

**`taskCause`** · `packages/agent-factory/src/notify/decisions.ts:63-69` · function · ×1 files · ×4 uses

```ts
export async function taskCause(id: string, asked = false): Promise<Cause | null>
```

The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a
decision). A wave's pending task (no record yet) answers its wave's notice.
