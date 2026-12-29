# `packages/agent-factory/src/agents/tool-failures.ts`

Logs the tool calls of agents and supervisors that ended in an error, and reads those logs back.

Engine threads are recorded by their follower and a supervisor's Pi session by its own hook. The entry goes into the log of the agent's plan when known, else into the factory's own.

Consumes:
- The rules that tell a command's non-zero exit and a probe from a failure
- The failure log of the run facts, and the memory-store folder of a plan

Provides:
- One log item per failed call with role, agent, tool, `action` argument and error text
- The failures of one plan's log, or of the factory home's, oldest first

Invariants:
- Recording never throws: a failure to record is only printed

State:
- `<memory store root>/<plan store>/run/tool-failures.jsonl` when the plan is known and its folder exists, else `<factory home>/tool-failures.jsonl`

Facts:
- It does not check whether a call failed: the caller passes only calls that ended in an error
- A bash command that ran and exited non-zero is its result and is not recorded unless it is a probe
- Probes are recorded and told apart by readers from the stored error, which is cut at 2000 characters: a long probe loses its exit status line and reads as a failure

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/pi/tool-failures.ts`](../pi/tool-failures.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](../stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](../stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFailure`](#interface-ToolFailure) | type | ×5 | ×14 |  | `packages/agent-factory/src/agents/tool-failures.ts:23` |
| [`readToolFailures`](#interface-readToolFailures) | function | ×2 | ×4 | The failures of `store`'s log, or with null of the factory home's, oldest first. | `packages/agent-factory/src/agents/tool-failures.ts:47-52` |
| [`recordToolFailure`](#interface-recordToolFailure) | function | ×2 | ×2 | Records the call if it failed, attributed to the role and plan `attribute` names (null: nothing is recorded). | `packages/agent-factory/src/agents/tool-failures.ts:26-44` |
| [`MAX_ERROR_CHARS`](#interface-MAX_ERROR_CHARS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-failures.ts:21` |

<a id="interface-ToolFailure"></a>

**`ToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:23` · type · ×5 files · ×14 uses

```ts
export type ToolFailure
```

<a id="interface-readToolFailures"></a>

**`readToolFailures`** · `packages/agent-factory/src/agents/tool-failures.ts:47-52` · function · ×2 files · ×4 uses

```ts
export async function readToolFailures(store: string | null): Promise<ToolFailure[]>
```

The failures of `store`'s log, or with null of the factory home's, oldest first.

<a id="interface-recordToolFailure"></a>

**`recordToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:26-44` · function · ×2 files · ×2 uses

```ts
export async function recordToolFailure(
  call: { tool: string; args: unknown; result: unknown; agent: string },
  attribute: () => Promise<{ role: string; plan: string | null } | null>,
): Promise<void>
```

Records the call if it failed, attributed to the role and plan `attribute` names (null: nothing is recorded).

<a id="interface-MAX_ERROR_CHARS"></a>

**`MAX_ERROR_CHARS`** · `packages/agent-factory/src/agents/tool-failures.ts:21` · constant · ×0 files · ×0 uses

```ts
export const MAX_ERROR_CHARS
```
