# `packages/agent-factory/src/actions/spawn-subagent-tool.ts`

The `spawn_subagent` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait.…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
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
| [`ScoutTracker`](#interface-ScoutTracker) | interface | ×5 | ×5 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:63-72` |
| [`createScoutTracker`](#interface-createScoutTracker) | function | ×2 | ×2 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:102-168` |
| [`FACTORY_AGENT_SPAWN_TOOL`](#interface-FACTORY_AGENT_SPAWN_TOOL) | constant | ×1 | ×1 | The tool of a factory agent: it always waits, and the subagent explores the agent's own folder on its type's tier. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:173-178` |
| [`RETIRED_SCOUT_TOOL`](#interface-RETIRED_SCOUT_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:187-197` |
| [`callOfRetiredScout`](#interface-callOfRetiredScout) | function | ×1 | ×1 | Today's call for the arguments of the retired `scout` tool; those its type does not take never had an effect and are… | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:200-205` |
| [`describeFactoryAgentSpawnTool`](#interface-describeFactoryAgentSpawnTool) | constant | ×1 | ×1 | Names a faulty definition instead of failing: a thread lists its tools as a whole. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:181-182` |
| [`spawnForFactoryAgent`](#interface-spawnForFactoryAgent) | function | ×1 | ×1 | A factory agent's call through `tracker`: it waits, and a report that is late is given up. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:211-222` |
| [`SCOUT_REPORT_TYPE`](#interface-SCOUT_REPORT_TYPE) | constant | ×0 | ×0 | The custom message that carries a scout's report to a coder. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:26` |
| [`ScoutCaller`](#interface-ScoutCaller) | type | ×0 | ×0 | Who calls the tool: the cwd the scout explores and the session its notices and joins are recorded for. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:46` |
| [`ScoutContext`](#interface-ScoutContext) | type | ×0 | ×0 | What the tool reads of a session's context. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:48` |
| [`ScoutReportDraft`](#interface-ScoutReportDraft) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:74` |
| [`ScoutToolOptions`](#interface-ScoutToolOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:56-61` |
| [`scoutEnded`](#interface-scoutEnded) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:76-78` |
| [`scoutReportText`](#interface-scoutReportText) | function | ×0 | ×0 | `factory: scout &lt;id> reported` (or how it ended) and its card's text. | `packages/agent-factory/src/actions/spawn-subagent-tool.ts:81-84` |

<a id="interface-ScoutTracker"></a>

**`ScoutTracker`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:63-72` · interface · ×5 files · ×5 uses

```ts
export interface ScoutTracker
```

<a id="interface-createScoutTracker"></a>

**`createScoutTracker`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:102-168` · function · ×2 files · ×2 uses

```ts
export function createScoutTracker(options: ScoutToolOptions): ScoutTracker
```

<a id="interface-FACTORY_AGENT_SPAWN_TOOL"></a>

**`FACTORY_AGENT_SPAWN_TOOL`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:173-178` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_AGENT_SPAWN_TOOL
```

The tool of a factory agent: it always waits, and the subagent explores the agent's own folder on its type's tier.

<a id="interface-RETIRED_SCOUT_TOOL"></a>

**`RETIRED_SCOUT_TOOL`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:187-197` · constant · ×1 files · ×1 uses

```ts
export const RETIRED_SCOUT_TOOL
```

<a id="interface-callOfRetiredScout"></a>

**`callOfRetiredScout`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:200-205` · function · ×1 files · ×1 uses

```ts
export function callOfRetiredScout({ concern, role, ...given }: Record<string, unknown>): Record<string, unknown>
```

Today's call for the arguments of the retired `scout` tool; those its type does not take never had an effect and are left out.

<a id="interface-describeFactoryAgentSpawnTool"></a>

**`describeFactoryAgentSpawnTool`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:181-182` · constant · ×1 files · ×1 uses

```ts
export const describeFactoryAgentSpawnTool
```

Names a faulty definition instead of failing: a thread lists its tools as a whole.

<a id="interface-spawnForFactoryAgent"></a>

**`spawnForFactoryAgent`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:211-222` · function · ×1 files · ×1 uses

```ts
export async function spawnForFactoryAgent(tracker: ScoutTracker, params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer>
```

A factory agent's call through `tracker`: it waits, and a report that is late is given up.

<a id="interface-SCOUT_REPORT_TYPE"></a>

**`SCOUT_REPORT_TYPE`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:26` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_REPORT_TYPE
```

The custom message that carries a scout's report to a coder.

<a id="interface-ScoutCaller"></a>

**`ScoutCaller`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:46` · type · ×0 files · ×0 uses

```ts
export type ScoutCaller
```

Who calls the tool: the cwd the scout explores and the session its notices and joins are recorded for.

<a id="interface-ScoutContext"></a>

**`ScoutContext`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:48` · type · ×0 files · ×0 uses

```ts
export type ScoutContext
```

What the tool reads of a session's context.

<a id="interface-ScoutReportDraft"></a>

**`ScoutReportDraft`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:74` · type · ×0 files · ×0 uses

```ts
export type ScoutReportDraft
```

<a id="interface-ScoutToolOptions"></a>

**`ScoutToolOptions`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:56-61` · interface · ×0 files · ×0 uses

```ts
export interface ScoutToolOptions
```

<a id="interface-scoutEnded"></a>

**`scoutEnded`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:76-78` · function · ×0 files · ×0 uses

```ts
export function scoutEnded(scout: ScoutView): boolean
```

<a id="interface-scoutReportText"></a>

**`scoutReportText`** · `packages/agent-factory/src/actions/spawn-subagent-tool.ts:81-84` · function · ×0 files · ×0 uses

```ts
export function scoutReportText(scout: ScoutView): string
```

`factory: scout <id> reported` (or how it ended) and its card's text.
