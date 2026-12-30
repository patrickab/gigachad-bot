# `packages/agent-factory/src/actions/spawn-subagent-tool.ts`

The tool that lets supervisors and factory agents start a read-only subagent and get its report once

A scout is a read-only subagent given one task. This file starts it, optionally waits for it, and keeps track of reports still owed, so a coder's turn does not end before its scouts reported and no report arrives twice.

Consumes:
- The `scouts.start`, `scouts.get` and `notices.claim` actions through the command-line child
- The subagent type descriptions and their start parameters

Provides:
- A tracker per session: start with or without waiting, and collect the reports a coder is owed
- The factory agent's variant, which may pick a `tier`, always waits, takes no `wait` or `repo` and gives up a late report
- The answer of a start names the `reads` paths that do not exist (`newPaths`), in the text too when the report already arrived elsewhere
- The report text delivered to a coder

Invariants:
- One report per scout: a waited call and the notifier claim the same key, and the notifier skips scouts a call waits for
- The wait names no session, so that `scouts.get` leaves the claim to the call

State:
- In memory per tracker: a coder's owed scouts with their directory, and the scouts a supervisor's call waits for

Facts:
- A wait ends after at most 15 minutes; an abort signal ends it with the scout as it stands
- A joined scout's notice stays due to the session that started it
- Any failure to read an owed scout, outside an abort, drops it from what is owed without a report
- Call parameters of the wrong form are passed on unchanged for the action to refuse

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](../agents/subagents.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../pi/index.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](../pi/register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/spawn-subagent-tool.ts`](../pi/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutTracker`](#interface-ScoutTracker) | interface | ×5 | ×5 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:62-71` |
| [`createScoutTracker`](#interface-createScoutTracker) | function | ×2 | ×2 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:101-177` |
| [`FACTORY_AGENT_SPAWN_TOOL`](#interface-FACTORY_AGENT_SPAWN_TOOL) | constant | ×1 | ×1 | The tool of a factory agent: it always waits, and the subagent explores the agent's own folder. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:180-183` |
| [`describeFactoryAgentSpawnTool`](#interface-describeFactoryAgentSpawnTool) | constant | ×1 | ×1 | Names a faulty definition instead of failing: a thread lists its tools as a whole. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:186-187` |
| [`spawnForFactoryAgent`](#interface-spawnForFactoryAgent) | function | ×1 | ×1 | A factory agent's call through `tracker`: it waits, and a report that is late is given up. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:193-203` |
| [`SCOUT_REPORT_TYPE`](#interface-SCOUT_REPORT_TYPE) | constant | ×0 | ×0 | The custom message that carries a scout's report to a coder. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:25` |
| [`ScoutCaller`](#interface-ScoutCaller) | type | ×0 | ×0 | Who calls the tool: the cwd the scout explores and the session its notices and joins are recorded for. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:45` |
| [`ScoutContext`](#interface-ScoutContext) | type | ×0 | ×0 | What the tool reads of a session's context. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:47` |
| [`ScoutReportDraft`](#interface-ScoutReportDraft) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:73` |
| [`ScoutToolOptions`](#interface-ScoutToolOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:55-60` |
| [`scoutEnded`](#interface-scoutEnded) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:75-77` |
| [`scoutReportText`](#interface-scoutReportText) | function | ×0 | ×0 | `factory: scout &lt;id> reported` (or how it ended) and its card's text. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:80-83` |

<a id="interface-ScoutTracker"></a>

**`ScoutTracker`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:62-71` · interface · ×5 files · ×5 uses

```ts
export interface ScoutTracker
```

<a id="interface-createScoutTracker"></a>

**`createScoutTracker`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:101-177` · function · ×2 files · ×2 uses

```ts
export function createScoutTracker(options: ScoutToolOptions): ScoutTracker
```

<a id="interface-FACTORY_AGENT_SPAWN_TOOL"></a>

**`FACTORY_AGENT_SPAWN_TOOL`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:180-183` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_AGENT_SPAWN_TOOL
```

The tool of a factory agent: it always waits, and the subagent explores the agent's own folder.

<a id="interface-describeFactoryAgentSpawnTool"></a>

**`describeFactoryAgentSpawnTool`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:186-187` · constant · ×1 files · ×1 uses

```ts
export const describeFactoryAgentSpawnTool
```

Names a faulty definition instead of failing: a thread lists its tools as a whole.

<a id="interface-spawnForFactoryAgent"></a>

**`spawnForFactoryAgent`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:193-203` · function · ×1 files · ×1 uses

```ts
export async function spawnForFactoryAgent(tracker: ScoutTracker, params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer>
```

A factory agent's call through `tracker`: it waits, and a report that is late is given up.

<a id="interface-SCOUT_REPORT_TYPE"></a>

**`SCOUT_REPORT_TYPE`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:25` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_REPORT_TYPE
```

The custom message that carries a scout's report to a coder.

<a id="interface-ScoutCaller"></a>

**`ScoutCaller`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:45` · type · ×0 files · ×0 uses

```ts
export type ScoutCaller
```

Who calls the tool: the cwd the scout explores and the session its notices and joins are recorded for.

<a id="interface-ScoutContext"></a>

**`ScoutContext`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:47` · type · ×0 files · ×0 uses

```ts
export type ScoutContext
```

What the tool reads of a session's context.

<a id="interface-ScoutReportDraft"></a>

**`ScoutReportDraft`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:73` · type · ×0 files · ×0 uses

```ts
export type ScoutReportDraft
```

<a id="interface-ScoutToolOptions"></a>

**`ScoutToolOptions`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:55-60` · interface · ×0 files · ×0 uses

```ts
export interface ScoutToolOptions
```

<a id="interface-scoutEnded"></a>

**`scoutEnded`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:75-77` · function · ×0 files · ×0 uses

```ts
export function scoutEnded(scout: ScoutView): boolean
```

<a id="interface-scoutReportText"></a>

**`scoutReportText`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:80-83` · function · ×0 files · ×0 uses

```ts
export function scoutReportText(scout: ScoutView): string
```

`factory: scout <id> reported` (or how it ended) and its card's text.
