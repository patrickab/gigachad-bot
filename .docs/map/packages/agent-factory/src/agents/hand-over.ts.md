# `packages/agent-factory/src/agents/hand-over.ts`

Records what result an agent's turn must hand over and what the agent handed in, checked against a schema.

A hand-over is the structured result an agent submits through a tool call. It is kept with the agent's factory session, so that any process, also one after a crash, can read it.

Consumes:
- The shared agent contracts, for checking a written value and reading a stored one
- The receiver's own check, which throws a `FactoryError` whose text the agent reads, or returns a note

Provides:
- Opening what a turn expects, taking each call of the agent, and reading the outcome: accepted, missing or refused
- The note of a passing check is added to the text the agent reads for its accepted call
- Counting of refusals by schema versus by check or effect
- The prompt asking once for a required hand-over that is missing

Invariants:
- Only entries of the turn opened last count; late calls of an earlier turn are ignored
- After 3 refusals in one turn (schema, check and effect together) no further call is taken
- An accepted value that could not be applied is withdrawn and counts as a refusal, once per hand-over id
- A call the opened turn does not expect stores and counts nothing

State:
- `<session dir>/hand-overs/<session id>.jsonl`, append only; a subfolder, because a `.jsonl` beside the session files would be found as a session

Facts:
- The value is stored as the agent sent it and read through the contract later, so values of older threads are read as the contract reads them now
- The receiver's check must only read: it may run several times
- An error of the check other than `FactoryError` propagates and records nothing

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](../wave/finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkOf`](#interface-checkOf) | function | ×7 | ×7 | `check` for any stored value: it gets the value of an older thread as the contract reads it now. | `packages/agent-factory/src/agents/hand-over.ts:41-43` |
| [`HandOverId`](#interface-HandOverId) | type | ×4 | ×4 |  | `packages/agent-factory/src/agents/hand-over.ts:17` |
| [`missingHandOverPrompt`](#interface-missingHandOverPrompt) | constant | ×3 | ×4 | Asks an agent that has the tool `name` for the hand-over its turn ended without. | `packages/agent-factory/src/agents/hand-over.ts:117` |
| [`readHandOver`](#interface-readHandOver) | function | ×3 | ×3 | What the opened turn handed over. Repeatable, also by another process after a crash; marks nothing. | `packages/agent-factory/src/agents/hand-over.ts:103-110` |
| [`canHandOverAgain`](#interface-canHandOverAgain) | function | ×2 | ×2 | Whether the opened turn may still take a hand-over: its refusals have not reached the limit. | `packages/agent-factory/src/agents/hand-over.ts:92-95` |
| [`handOverRefusals`](#interface-handOverRefusals) | function | ×2 | ×2 | How often the opened turn's calls were refused: `malformed` by the schema, `refused` by the check or the effect. | `packages/agent-factory/src/agents/hand-over.ts:127-131` |
| [`isHandOverAskDue`](#interface-isHandOverAskDue) | constant | ×2 | ×2 | Whether a turn that ended by itself is asked for its hand-over: a required one that is missing, once. | `packages/agent-factory/src/agents/hand-over.ts:113-114` |
| [`openHandOver`](#interface-openHandOver) | function | ×2 | ×3 | Before the turn is sent; null: it expects none. Replaces what an earlier turn of the session expected. | `packages/agent-factory/src/agents/hand-over.ts:98-100` |
| [`takeHandOver`](#interface-takeHandOver) | function | ×2 | ×3 | Takes what the agent hands over: stores it when the opened turn expects `contract`, the value fits its schema and… | `packages/agent-factory/src/agents/hand-over.ts:137-159` |
| [`HandOverCheck`](#interface-HandOverCheck) | type | ×1 | ×1 | What only the receiver can check: throws a `FactoryError` with the text the agent reads; a returned note is added to… | `packages/agent-factory/src/agents/hand-over.ts:38` |
| [`HandOverOutcome`](#interface-HandOverOutcome) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/hand-over.ts:27-32` |
| [`TurnHandOver`](#interface-TurnHandOver) | type | ×1 | ×1 | What one turn expects. A turn without one expects none. | `packages/agent-factory/src/agents/hand-over.ts:20-25` |
| [`refuseHandOver`](#interface-refuseHandOver) | function | ×1 | ×1 | The accepted hand-over `id` could not be applied: counts as a refusal, once per id. False when the limit is reached. | `packages/agent-factory/src/agents/hand-over.ts:120-124` |
| [`MAX_HAND_OVER_REFUSALS`](#interface-MAX_HAND_OVER_REFUSALS) | constant | ×0 | ×0 | How many refusals one opened turn may take, whoever refused: the schema, the receiver's check or its effect. | `packages/agent-factory/src/agents/hand-over.ts:15` |

<a id="interface-checkOf"></a>

**`checkOf`** · `packages/agent-factory/src/agents/hand-over.ts:41-43` · function · ×7 files · ×7 uses

```ts
export function checkOf<T>(contract: AgentContract<T>, check: HandOverCheck<T>): HandOverCheck<unknown>
```

`check` for any stored value: it gets the value of an older thread as the contract reads it now.

<a id="interface-HandOverId"></a>

**`HandOverId`** · `packages/agent-factory/src/agents/hand-over.ts:17` · type · ×4 files · ×4 uses

```ts
export type HandOverId
```

<a id="interface-missingHandOverPrompt"></a>

**`missingHandOverPrompt`** · `packages/agent-factory/src/agents/hand-over.ts:117` · constant · ×3 files · ×4 uses

```ts
export const missingHandOverPrompt
```

Asks an agent that has the tool `name` for the hand-over its turn ended without.

<a id="interface-readHandOver"></a>

**`readHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:103-110` · function · ×3 files · ×3 uses

```ts
export async function readHandOver<T>(session: AgentSession, contract: AgentContract<T>): Promise<HandOverOutcome<T>>
```

What the opened turn handed over. Repeatable, also by another process after a crash; marks nothing.

<a id="interface-canHandOverAgain"></a>

**`canHandOverAgain`** · `packages/agent-factory/src/agents/hand-over.ts:92-95` · function · ×2 files · ×2 uses

```ts
export async function canHandOverAgain(session: AgentSession): Promise<boolean>
```

Whether the opened turn may still take a hand-over: its refusals have not reached the limit.

<a id="interface-handOverRefusals"></a>

**`handOverRefusals`** · `packages/agent-factory/src/agents/hand-over.ts:127-131` · function · ×2 files · ×2 uses

```ts
export async function handOverRefusals(session: AgentSession): Promise<{ malformed: number; refused: number }>
```

How often the opened turn's calls were refused: `malformed` by the schema, `refused` by the check or the effect.

<a id="interface-isHandOverAskDue"></a>

**`isHandOverAskDue`** · `packages/agent-factory/src/agents/hand-over.ts:113-114` · constant · ×2 files · ×2 uses

```ts
export const isHandOverAskDue
```

Whether a turn that ended by itself is asked for its hand-over: a required one that is missing, once.

<a id="interface-openHandOver"></a>

**`openHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:98-100` · function · ×2 files · ×3 uses

```ts
export async function openHandOver(session: AgentSession, turn: TurnHandOver<unknown> | null): Promise<void>
```

Before the turn is sent; null: it expects none. Replaces what an earlier turn of the session expected.

<a id="interface-takeHandOver"></a>

**`takeHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:137-159` · function · ×2 files · ×3 uses

```ts
export async function takeHandOver(
  session: AgentSession,
  contract: AgentContract<unknown>,
  value: unknown,
  check: (value: unknown, given: Json | null) => Awaitable<string | void>,
): Promise<{ isAccepted: boolean; text: string }>
```

Takes what the agent hands over: stores it when the opened turn expects `contract`, the value fits its schema and
`check` lets it pass. The text is for the agent; a refusal of a call the turn does not expect counts nothing.

<a id="interface-HandOverCheck"></a>

**`HandOverCheck`** · `packages/agent-factory/src/agents/hand-over.ts:38` · type · ×1 files · ×1 uses

```ts
export type HandOverCheck<T>
```

What only the receiver can check: throws a `FactoryError` with the text the agent reads; a returned note is added to the
text of the accepted call. Only reads, and may run several times.

<a id="interface-HandOverOutcome"></a>

**`HandOverOutcome`** · `packages/agent-factory/src/agents/hand-over.ts:27-32` · type · ×1 files · ×2 uses

```ts
export type HandOverOutcome<T>
```

<a id="interface-TurnHandOver"></a>

**`TurnHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:20-25` · type · ×1 files · ×1 uses

```ts
export type TurnHandOver<T>
```

What one turn expects. A turn without one expects none.

<a id="interface-refuseHandOver"></a>

**`refuseHandOver`** · `packages/agent-factory/src/agents/hand-over.ts:120-124` · function · ×1 files · ×1 uses

```ts
export async function refuseHandOver(session: AgentSession, id: HandOverId, reason: string): Promise<boolean>
```

The accepted hand-over `id` could not be applied: counts as a refusal, once per id. False when the limit is reached.

<a id="interface-MAX_HAND_OVER_REFUSALS"></a>

**`MAX_HAND_OVER_REFUSALS`** · `packages/agent-factory/src/agents/hand-over.ts:15` · constant · ×0 files · ×0 uses

```ts
export const MAX_HAND_OVER_REFUSALS
```

How many refusals one opened turn may take, whoever refused: the schema, the receiver's check or its effect.
