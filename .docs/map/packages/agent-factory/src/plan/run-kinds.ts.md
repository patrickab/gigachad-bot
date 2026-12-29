# `packages/agent-factory/src/plan/run-kinds.ts`

Decides who can message whom in a wave's shared pool and between a plan's architect and its supervisor.

Reviewers and architects live for one run only. The `wave/<wave>` pool lets coders, reviewers and the orchestrator of a wave reach each other directly, and `architect/<plan store>` connects a plan's architect with its supervisor.

Consumes:
- Who a session is and who supervises (`plan-supervisors.ts`)
- Launch records of agents and the engine, which says whether a thread runs a turn
- Wave and task records with each task's last recorded state

Provides:
- The `wave` and `architect` pool kinds, with variants that take the running check as a parameter
- Reviewers and architects are reached only inside a running turn; a message to a finished one goes back

Invariants:
- A coder is a member until its task is final, dropped or removed
- A reviewer or architect is listed only while its thread runs a turn, since a message to a finished one would start a turn whose result nobody reads
- An engine that cannot be reached rejects instead of reading as nobody running

Facts:
- Reviewers and architects are addressed by their thread id; coders keep the address of their own coder pool, so their runner fetches these messages too
- The orchestrator is listed here to reviewers and itself, not to coders, who reach it in their own pools
- An orchestrator sees only itself and the reviewers here
- A supervisor gets an architect seat only for plan stores where an architect runs now

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/message-kinds.ts`](message-kinds.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`architectKind`](#interface-architectKind) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/run-kinds.ts:224` |
| [`waveKind`](#interface-waveKind) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/run-kinds.ts:223` |
| [`architectKindWith`](#interface-architectKindWith) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/run-kinds.ts:177-221` |
| [`waveKindWith`](#interface-waveKindWith) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/run-kinds.ts:115-166` |

<a id="interface-architectKind"></a>

**`architectKind`** · `packages/agent-factory/src/plan/run-kinds.ts:224` · constant · ×1 files · ×1 uses

```ts
export const architectKind
```

<a id="interface-waveKind"></a>

**`waveKind`** · `packages/agent-factory/src/plan/run-kinds.ts:223` · constant · ×1 files · ×1 uses

```ts
export const waveKind
```

<a id="interface-architectKindWith"></a>

**`architectKindWith`** · `packages/agent-factory/src/plan/run-kinds.ts:177-221` · constant · ×0 files · ×0 uses

```ts
export const architectKindWith
```

<a id="interface-waveKindWith"></a>

**`waveKindWith`** · `packages/agent-factory/src/plan/run-kinds.ts:115-166` · constant · ×0 files · ×0 uses

```ts
export const waveKindWith
```
