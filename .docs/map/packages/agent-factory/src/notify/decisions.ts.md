# `packages/agent-factory/src/notify/decisions.ts`

Logs the decisions of a supervisor and its waves' orchestrators and finds the open notice each one answers.

When a supervisor retries a wave or answers a coder, that settles a notice shown earlier. This file works out that notice from the current state, so clients can tie the answer to the question. The log also holds decisions the supervisor took on the owner's behalf.

Consumes:
- Current tasks and waves, read at the moment of the action
- The notice keys as the notification rules compute them

Provides:
- Per action the notice it settles, or the verdict that it is no decision
- A session's decisions in the order they were taken

Invariants:
- Keys come from the notification code itself, never rebuilt here, but the answered key can be one never sent: a block grouped with others reaches the supervisor under the first block's key
- A coder's question in an orchestrated wave that builds or orchestrates answers the orchestrator's note that passed it on, and nothing while no note has
- Any other task whose wave is not building, or that the standstill of its stuck wave names, answers its wave's notice, since the wave speaks for it then
- The stored shape changes only by additions: gigachad-bot reads it

State:
- `<factory home>/decisions/<session>.jsonl`, append-only, one file per supervisor session

Facts:
- The cause must be read before the action changes the state, or the open notice is gone
- Null and an empty cause differ: null means the action is no decision, an empty one a decision that settles nothing open
- Only notices that need attention can be answered; quiet ones never count as settled
- A wave stands still when it builds, nothing of it runs or can start and nobody was asked; it is stuck once its orchestrator, if it has one, was told
- While a standstill's wave is not yet stuck, an action on a task it names answers the task's own key, although the notifier holds that notice back

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](../actions/actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](../actions/actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Cause`](#interface-Cause) | type | ×2 | ×4 | What a decision answers: the notice key it settles, absent when it settles nothing open. | `packages/agent-factory/src/notify/decisions.ts:30` |
| [`appendDecision`](#interface-appendDecision) | function | ×2 | ×2 |  | `packages/agent-factory/src/notify/decisions.ts:117-119` |
| [`waveCause`](#interface-waveCause) | function | ×2 | ×5 | The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision). | `packages/agent-factory/src/notify/decisions.ts:81-86` |
| [`OnBehalf`](#interface-OnBehalf) | type | ×1 | ×2 | A decision taken on the owner's behalf: what was decided, the option rejected, the record id it belongs to. | `packages/agent-factory/src/notify/decisions.ts:33` |
| [`contractCause`](#interface-contractCause) | function | ×1 | ×1 | The latest rejection or block among the waves of `plan` that list the contract `name`. | `packages/agent-factory/src/notify/decisions.ts:95-106` |
| [`orchestratorQuestionCause`](#interface-orchestratorQuestionCause) | function | ×1 | ×1 | The cause of `waves.message` on wave `id`: the orchestrator's open question. | `packages/agent-factory/src/notify/decisions.ts:89-92` |
| [`readDecisions`](#interface-readDecisions) | function | ×1 | ×1 | The decisions of `origin` in the order they were taken; none without a log. | `packages/agent-factory/src/notify/decisions.ts:122-131` |
| [`taskCause`](#interface-taskCause) | function | ×1 | ×4 | The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a… | `packages/agent-factory/src/notify/decisions.ts:72-78` |
| [`DecisionEntry`](#interface-DecisionEntry) | type | ×0 | ×0 | One decision of a session, as `decisions.list` answers it; `onBehalf` only on one recorded by `decisions.record`. | `packages/agent-factory/src/notify/decisions.ts:36` |
| [`decisionsPath`](#interface-decisionsPath) | function | ×0 | ×0 |  | `packages/agent-factory/src/notify/decisions.ts:108-111` |

<a id="interface-Cause"></a>

**`Cause`** · `packages/agent-factory/src/notify/decisions.ts:30` · type · ×2 files · ×4 uses

```ts
export type Cause
```

What a decision answers: the notice key it settles, absent when it settles nothing open.

<a id="interface-appendDecision"></a>

**`appendDecision`** · `packages/agent-factory/src/notify/decisions.ts:117-119` · function · ×2 files · ×2 uses

```ts
export async function appendDecision(origin: string, card: FactoryCard, onBehalf?: OnBehalf): Promise<void>
```

<a id="interface-waveCause"></a>

**`waveCause`** · `packages/agent-factory/src/notify/decisions.ts:81-86` · function · ×2 files · ×5 uses

```ts
export async function waveCause(id: string, stages?: readonly WaveStage[]): Promise<Cause | null>
```

The cause of an action on wave `id`. `stages`: only a wave in one of them is settled (null: not a decision).

<a id="interface-OnBehalf"></a>

**`OnBehalf`** · `packages/agent-factory/src/notify/decisions.ts:33` · type · ×1 files · ×2 uses

```ts
export type OnBehalf
```

A decision taken on the owner's behalf: what was decided, the option rejected, the record id it belongs to.

<a id="interface-contractCause"></a>

**`contractCause`** · `packages/agent-factory/src/notify/decisions.ts:95-106` · function · ×1 files · ×1 uses

```ts
export async function contractCause(plan: string, name: string): Promise<Cause>
```

The latest rejection or block among the waves of `plan` that list the contract `name`.

<a id="interface-orchestratorQuestionCause"></a>

**`orchestratorQuestionCause`** · `packages/agent-factory/src/notify/decisions.ts:89-92` · function · ×1 files · ×1 uses

```ts
export async function orchestratorQuestionCause(id: string): Promise<Cause>
```

The cause of `waves.message` on wave `id`: the orchestrator's open question.

<a id="interface-readDecisions"></a>

**`readDecisions`** · `packages/agent-factory/src/notify/decisions.ts:122-131` · function · ×1 files · ×1 uses

```ts
export async function readDecisions(origin: string): Promise<DecisionEntry[]>
```

The decisions of `origin` in the order they were taken; none without a log.

<a id="interface-taskCause"></a>

**`taskCause`** · `packages/agent-factory/src/notify/decisions.ts:72-78` · function · ×1 files · ×4 uses

```ts
export async function taskCause(id: string, asked = false): Promise<Cause | null>
```

The cause of an action on task `id`. `asked`: only a task in `waiting_answer` or `blocked` is settled (null: not a
decision). A wave's pending task (no record yet) answers its wave's notice.

<a id="interface-DecisionEntry"></a>

**`DecisionEntry`** · `packages/agent-factory/src/notify/decisions.ts:36` · type · ×0 files · ×0 uses

```ts
export type DecisionEntry
```

One decision of a session, as `decisions.list` answers it; `onBehalf` only on one recorded by `decisions.record`.

<a id="interface-decisionsPath"></a>

**`decisionsPath`** · `packages/agent-factory/src/notify/decisions.ts:108-111` · function · ×0 files · ×0 uses

```ts
export function decisionsPath(origin: string): string
```
