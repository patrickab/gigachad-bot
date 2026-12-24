# `packages/agent-factory/src/agents/wave-flow.ts`

Works out how well a wave used its time: coders running in parallel, the longest chain of dependent tasks, idle time.

A wave is a group of tasks built together, some of which wait for others. These figures show whether it was slowed by its dependencies, by too few running coders or by nobody working. The wave's kept table is assembled from them; the calculation itself does no I/O.

Consumes:
- Time spans of tasks, agents and the building window, which the wave's table assembly reads from its records

Provides:
- Average and peak of running coders against tasks free to start
- The dependency chain with the most free time, split into coding and every other state
- The time in which no agent of the wave worked

Invariants:
- A task is free from its declaration and the completion of all its predecessors until it is done or cancelled, at the latest until the building window ends
- A task whose predecessor never completes, or names no task, is never free and appears in no figure of free tasks
- Coder figures are cut to the building window, idle time to the whole wave

Facts:
- Coder figures and the chain are null until any task started; idle time is always given
- Time a task was free before its first state is reported as `unstarted`
- A span ending exactly where another starts does not count as overlap in the peaks

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FlowTask`](#interface-FlowTask) | interface | ×2 | ×3 |  | `packages/agent-factory/src/agents/wave-flow.ts:14-19` |
| [`FlowState`](#interface-FlowState) | type | ×1 | ×3 |  | `packages/agent-factory/src/agents/wave-flow.ts:13` |
| [`Span`](#interface-Span) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/wave-flow.ts:12` |
| [`waveFlow`](#interface-waveFlow) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/wave-flow.ts:30-39` |
| [`FlowInput`](#interface-FlowInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/wave-flow.ts:20-26` |

<a id="interface-FlowTask"></a>

**`FlowTask`** · `packages/agent-factory/src/agents/wave-flow.ts:14-19` · interface · ×2 files · ×3 uses

```ts
export interface FlowTask
```

<a id="interface-FlowState"></a>

**`FlowState`** · `packages/agent-factory/src/agents/wave-flow.ts:13` · type · ×1 files · ×3 uses

```ts
export type FlowState
```

<a id="interface-Span"></a>

**`Span`** · `packages/agent-factory/src/agents/wave-flow.ts:12` · type · ×1 files · ×2 uses

```ts
export type Span
```

<a id="interface-waveFlow"></a>

**`waveFlow`** · `packages/agent-factory/src/agents/wave-flow.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function waveFlow(input: FlowInput): WaveFlow
```

<a id="interface-FlowInput"></a>

**`FlowInput`** · `packages/agent-factory/src/agents/wave-flow.ts:20-26` · interface · ×0 files · ×0 uses

```ts
export interface FlowInput
```
