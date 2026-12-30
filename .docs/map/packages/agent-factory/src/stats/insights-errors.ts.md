# `packages/agent-factory/src/stats/insights-errors.ts`

Computes the failure part of the factory's statistics: failed tool calls, probes and model provider incidents.

A probe is a tool call that fails as a normal way of looking something up, such as listing a missing path; it is counted apart so that failure figures show real trouble.

Consumes:
- Tool-failure entries and provider events that insights.ts has already read and limited to the scope
- The probe rule of agents/session-figures.ts

Provides:
- Failures and probes per tool, split by agent role, most first
- The provider error log, oldest first, with counts per kind and per provider

Invariants:
- Failures and probes are null (unknown) when insights.ts passes no entries, the error log when no scope wave is covered

Facts:
- One provider incident can record several events, so incidents are counted from `stop_reason` and `slow_response` only; summing the kinds overcounts
- Entries of roles that are no agent type, such as the supervisor, are left out of the tool counts; those of former agent roles still count
- Over all waves every provider event is listed, those outside any wave included

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`errorsOf`](#interface-errorsOf) | function | ×1 | ×1 | The scope's provider events, oldest first, with counts; null when no scope wave is covered. Scope all lists every event. | `packages/agent-factory/src/stats/insights-errors.ts:54-71` |
| [`failuresOf`](#interface-failuresOf) | function | ×1 | ×1 | Failed calls per tool split by role, probes left out, most failures first; null: no log covers the scope. | `packages/agent-factory/src/stats/insights-errors.ts:41-45` |
| [`probesOf`](#interface-probesOf) | function | ×1 | ×1 | Probes per tool split by role, most first; null: no log covers the scope. | `packages/agent-factory/src/stats/insights-errors.ts:48-51` |

<a id="interface-errorsOf"></a>

**`errorsOf`** · `packages/agent-factory/src/stats/insights-errors.ts:54-71` · function · ×1 files · ×1 uses

```ts
export function errorsOf(waves: readonly InsightWave[], facts: RunFacts, scope: "all" | "wave"): ErrorLog | null
```

The scope's provider events, oldest first, with counts; null when no scope wave is covered. Scope all lists every event.

<a id="interface-failuresOf"></a>

**`failuresOf`** · `packages/agent-factory/src/stats/insights-errors.ts:41-45` · function · ×1 files · ×1 uses

```ts
export function failuresOf(entries: readonly ToolFailure[] | null): ToolFailures[] | null
```

Failed calls per tool split by role, probes left out, most failures first; null: no log covers the scope.

<a id="interface-probesOf"></a>

**`probesOf`** · `packages/agent-factory/src/stats/insights-errors.ts:48-51` · function · ×1 files · ×1 uses

```ts
export function probesOf(entries: readonly ToolFailure[] | null): ToolProbes[] | null
```

Probes per tool split by role, most first; null: no log covers the scope.
