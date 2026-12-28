# `packages/agent-factory/src/agents/subagents.ts`

Defines each subagent type (scout, explainer): its parameters and the text of the tool that starts one.

A subagent is an agent that takes one task from its caller and returns one report. The action that starts one, the start tools, the stored record and the runner all read a type's entry here, so a further type is an entry here plus its role row.

Consumes:
- The agent definitions' descriptions, read when the tool text is built

Provides:
- Per type the parameters it takes beside its task and whether the supervisor may pick its tier
- The name, description and parameters of the `spawn_subagent` tool

Facts:
- The report's shape is not declared here: both types hand it over with the `submit_report` contract of `agents/contracts`, so anything structured in it is text inside one string
- Every Pi session loads this module to register the tool, so the texts holding definition descriptions are built when asked for: a faulty definition must not stop a load
- The call's schema leaves `params` open; `subagentParams` in `scouts.ts` checks them against the type's entry

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-definitions.ts`](agent-definitions.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/pi/spawn-subagent-tool.ts`](../pi/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SPAWN_SUBAGENT_TOOL_NAME`](#interface-SPAWN_SUBAGENT_TOOL_NAME) | constant | ×5 | ×5 |  | `packages/agent-factory/src/agents/subagents.ts:114` |
| [`SUBAGENT_START_PARAMS`](#interface-SUBAGENT_START_PARAMS) | constant | ×3 | ×3 |  | `packages/agent-factory/src/agents/subagents.ts:76-81` |
| [`SUBAGENTS`](#interface-SUBAGENTS) | constant | ×2 | ×4 |  | `packages/agent-factory/src/agents/subagents.ts:43-60` |
| [`SUBAGENT_TYPES`](#interface-SUBAGENT_TYPES) | constant | ×2 | ×3 |  | `packages/agent-factory/src/agents/subagents.ts:63` |
| [`describeSubagentsOrFault`](#interface-describeSubagentsOrFault) | function | ×2 | ×2 | `describeSubagents`, or which definition is faulty: for a text whose failure would take the other actions or tools with… | `packages/agent-factory/src/agents/subagents.ts:105-112` |
| [`CALL_PARAMS`](#interface-CALL_PARAMS) | constant | ×1 | ×2 | The parameters of every type that say how a call is made: no part of the agent's brief or of its record, and not a… | `packages/agent-factory/src/agents/subagents.ts:37-40` |
| [`SCOUT_LENGTHS`](#interface-SCOUT_LENGTHS) | constant | ×1 | ×1 | How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`). | `packages/agent-factory/src/agents/subagents.ts:21` |
| [`SUPERVISOR_SCOUT_TIERS`](#interface-SUPERVISOR_SCOUT_TIERS) | constant | ×1 | ×2 | The tiers the supervisor may pick, for the types whose entry allows it. | `packages/agent-factory/src/agents/subagents.ts:25` |
| [`ScoutLength`](#interface-ScoutLength) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/subagents.ts:22` |
| [`SubagentParams`](#interface-SubagentParams) | type | ×1 | ×2 | The parameters of any type; which of them a type takes stands in its entry. | `packages/agent-factory/src/agents/subagents.ts:70` |
| [`SubagentTaskParams`](#interface-SubagentTaskParams) | type | ×1 | ×5 | What the agent's record keeps of them. | `packages/agent-factory/src/agents/subagents.ts:72` |
| [`SubagentType`](#interface-SubagentType) | type | ×1 | ×8 |  | `packages/agent-factory/src/agents/subagents.ts:62` |
| [`describeSpawnSubagentTool`](#interface-describeSpawnSubagentTool) | function | ×1 | ×1 | The supervisor's form; a factory agent is not offered `tier` and `CALL_PARAMS`. | `packages/agent-factory/src/agents/subagents.ts:117-126` |
| [`SubagentDefinition`](#interface-SubagentDefinition) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/subagents.ts:27-34` |
| [`describeSubagents`](#interface-describeSubagents) | function | ×0 | ×0 | One line per type, then one per parameter: its form, the types that take it when not all do, what it means. `without`:… | `packages/agent-factory/src/agents/subagents.ts:90-102` |

<a id="interface-SPAWN_SUBAGENT_TOOL_NAME"></a>

**`SPAWN_SUBAGENT_TOOL_NAME`** · `packages/agent-factory/src/agents/subagents.ts:114` · constant · ×5 files · ×5 uses

```ts
export const SPAWN_SUBAGENT_TOOL_NAME
```

<a id="interface-SUBAGENT_START_PARAMS"></a>

**`SUBAGENT_START_PARAMS`** · `packages/agent-factory/src/agents/subagents.ts:76-81` · constant · ×3 files · ×3 uses

```ts
export const SUBAGENT_START_PARAMS
```

<a id="interface-SUBAGENTS"></a>

**`SUBAGENTS`** · `packages/agent-factory/src/agents/subagents.ts:43-60` · constant · ×2 files · ×4 uses

```ts
export const SUBAGENTS
```

<a id="interface-SUBAGENT_TYPES"></a>

**`SUBAGENT_TYPES`** · `packages/agent-factory/src/agents/subagents.ts:63` · constant · ×2 files · ×3 uses

```ts
export const SUBAGENT_TYPES
```

<a id="interface-describeSubagentsOrFault"></a>

**`describeSubagentsOrFault`** · `packages/agent-factory/src/agents/subagents.ts:105-112` · function · ×2 files · ×2 uses

```ts
export function describeSubagentsOrFault(without?: Properties): string
```

`describeSubagents`, or which definition is faulty: for a text whose failure would take the other actions or tools with it.

<a id="interface-CALL_PARAMS"></a>

**`CALL_PARAMS`** · `packages/agent-factory/src/agents/subagents.ts:37-40` · constant · ×1 files · ×2 uses

```ts
export const CALL_PARAMS
```

The parameters of every type that say how a call is made: no part of the agent's brief or of its record, and not a factory agent's to give.

<a id="interface-SCOUT_LENGTHS"></a>

**`SCOUT_LENGTHS`** · `packages/agent-factory/src/agents/subagents.ts:21` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_LENGTHS
```

How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`).

<a id="interface-SUPERVISOR_SCOUT_TIERS"></a>

**`SUPERVISOR_SCOUT_TIERS`** · `packages/agent-factory/src/agents/subagents.ts:25` · constant · ×1 files · ×2 uses

```ts
export const SUPERVISOR_SCOUT_TIERS
```

The tiers the supervisor may pick, for the types whose entry allows it.

<a id="interface-ScoutLength"></a>

**`ScoutLength`** · `packages/agent-factory/src/agents/subagents.ts:22` · type · ×1 files · ×1 uses

```ts
export type ScoutLength
```

<a id="interface-SubagentParams"></a>

**`SubagentParams`** · `packages/agent-factory/src/agents/subagents.ts:70` · type · ×1 files · ×2 uses

```ts
export type SubagentParams
```

The parameters of any type; which of them a type takes stands in its entry.

<a id="interface-SubagentTaskParams"></a>

**`SubagentTaskParams`** · `packages/agent-factory/src/agents/subagents.ts:72` · type · ×1 files · ×5 uses

```ts
export type SubagentTaskParams
```

What the agent's record keeps of them.

<a id="interface-SubagentType"></a>

**`SubagentType`** · `packages/agent-factory/src/agents/subagents.ts:62` · type · ×1 files · ×8 uses

```ts
export type SubagentType
```

<a id="interface-describeSpawnSubagentTool"></a>

**`describeSpawnSubagentTool`** · `packages/agent-factory/src/agents/subagents.ts:117-126` · function · ×1 files · ×1 uses

```ts
export function describeSpawnSubagentTool(): string
```

The supervisor's form; a factory agent is not offered `tier` and `CALL_PARAMS`.

<a id="interface-SubagentDefinition"></a>

**`SubagentDefinition`** · `packages/agent-factory/src/agents/subagents.ts:27-34` · interface · ×0 files · ×0 uses

```ts
export interface SubagentDefinition
```

<a id="interface-describeSubagents"></a>

**`describeSubagents`** · `packages/agent-factory/src/agents/subagents.ts:90-102` · function · ×0 files · ×0 uses

```ts
export function describeSubagents(without: Properties = {}): string
```

One line per type, then one per parameter: its form, the types that take it when not all do, what it means. `without`: parameters left out.
