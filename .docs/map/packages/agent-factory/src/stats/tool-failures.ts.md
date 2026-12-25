# `packages/agent-factory/src/stats/tool-failures.ts`

Records failed tool calls of the factory's Pi agents and the supervisor, and reads those logs back.

It hooks into the Pi of each agent in a pi-slot host, and as the supervisor into any other Pi session that loads the factory extension, and writes one entry per recorded failure, so reports and statistics can show which tools fail for which role. Agents run as engine threads do not load the agents' hook, so their failures are not logged under their role.

Consumes:
- Pi's tool start and end events
- An attribution callback that names the role and plan, or nothing to record nothing
- The failure rules in agents/session-figures.ts and the log format and location in base/run-facts.ts

Provides:
- Failure entries with role, session, tool, action and error text, oldest first
- An empty list for a log that does not exist

Invariants:
- Recording never breaks the agent: an error while recording is only printed

State:
- `run/tool-failures.jsonl` in the plan's store, or `tool-failures.jsonl` in the factory home when there is no plan or its store is missing

Facts:
- A shell command that ran and exited non-zero is a result and is not recorded, unless it is a probe (a lookup that fails normally)
- Probes are stored like failures: readers must separate them with the probe rule
- Errors are cut at 2000 characters, which can drop the exit status line, so a long probe then reads as a failure
- The factory home's log also receives failed writes of the run facts

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/factory-agent.ts`](../pi/factory-agent.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](plan-report.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFailure`](#interface-ToolFailure) | type | ×5 | ×14 |  | `packages/agent-factory/src/stats/tool-failures.ts:22` |
| [`readToolFailures`](#interface-readToolFailures) | function | ×2 | ×4 | The failures of `store`'s log, or with null of the factory home's, oldest first. | `packages/agent-factory/src/stats/tool-failures.ts:59-64` |
| [`recordToolFailures`](#interface-recordToolFailures) | function | ×2 | ×2 | Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is… | `packages/agent-factory/src/stats/tool-failures.ts:30-56` |
| [`MAX_ERROR_CHARS`](#interface-MAX_ERROR_CHARS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/stats/tool-failures.ts:20` |

<a id="interface-ToolFailure"></a>

**`ToolFailure`** · `packages/agent-factory/src/stats/tool-failures.ts:22` · type · ×5 files · ×14 uses

```ts
export type ToolFailure
```

<a id="interface-readToolFailures"></a>

**`readToolFailures`** · `packages/agent-factory/src/stats/tool-failures.ts:59-64` · function · ×2 files · ×4 uses

```ts
export async function readToolFailures(store: string | null): Promise<ToolFailure[]>
```

The failures of `store`'s log, or with null of the factory home's, oldest first.

<a id="interface-recordToolFailures"></a>

**`recordToolFailures`** · `packages/agent-factory/src/stats/tool-failures.ts:30-56` · function · ×2 files · ×2 uses

```ts
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void
```

Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded).

<a id="interface-MAX_ERROR_CHARS"></a>

**`MAX_ERROR_CHARS`** · `packages/agent-factory/src/stats/tool-failures.ts:20` · constant · ×0 files · ×0 uses

```ts
export const MAX_ERROR_CHARS
```
