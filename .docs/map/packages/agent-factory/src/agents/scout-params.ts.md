# `packages/agent-factory/src/agents/scout-params.ts`

What a scout call takes and how agents are told of it: the parameters of `scouts.start`, and the `scout` tool's name…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](../actions/scout-tool.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](../pi/scout-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SCOUT_START_PARAMS`](#interface-SCOUT_START_PARAMS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/scout-params.ts:22-31` |
| [`SCOUT_TOOL_NAME`](#interface-SCOUT_TOOL_NAME) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/scout-params.ts:35` |
| [`ScoutLength`](#interface-ScoutLength) | type | ×2 | ×3 |  | `packages/agent-factory/src/agents/scout-params.ts:17` |
| [`SCOUT_LENGTHS`](#interface-SCOUT_LENGTHS) | constant | ×1 | ×1 | How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`). | `packages/agent-factory/src/agents/scout-params.ts:16` |
| [`SCOUT_ROLES`](#interface-SCOUT_ROLES) | constant | ×1 | ×1 | The agent roles a scout runs as. | `packages/agent-factory/src/agents/scout-params.ts:12` |
| [`SCOUT_START_SCHEMA`](#interface-SCOUT_START_SCHEMA) | constant | ×1 | ×1 | The schema of a `scouts.start` call, as its action checks it. | `packages/agent-factory/src/agents/scout-params.ts:33` |
| [`SCOUT_TOOL_DESCRIPTION`](#interface-SCOUT_TOOL_DESCRIPTION) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/scout-params.ts:37-44` |
| [`SUPERVISOR_SCOUT_TIERS`](#interface-SUPERVISOR_SCOUT_TIERS) | constant | ×1 | ×2 | The tiers the supervisor may pick for its scouts. | `packages/agent-factory/src/agents/scout-params.ts:20` |
| [`ScoutRole`](#interface-ScoutRole) | type | ×1 | ×6 |  | `packages/agent-factory/src/agents/scout-params.ts:13` |

<a id="interface-SCOUT_START_PARAMS"></a>

**`SCOUT_START_PARAMS`** · `packages/agent-factory/src/agents/scout-params.ts:22-31` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_START_PARAMS
```

<a id="interface-SCOUT_TOOL_NAME"></a>

**`SCOUT_TOOL_NAME`** · `packages/agent-factory/src/agents/scout-params.ts:35` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_TOOL_NAME
```

<a id="interface-ScoutLength"></a>

**`ScoutLength`** · `packages/agent-factory/src/agents/scout-params.ts:17` · type · ×2 files · ×3 uses

```ts
export type ScoutLength
```

<a id="interface-SCOUT_LENGTHS"></a>

**`SCOUT_LENGTHS`** · `packages/agent-factory/src/agents/scout-params.ts:16` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_LENGTHS
```

How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`).

<a id="interface-SCOUT_ROLES"></a>

**`SCOUT_ROLES`** · `packages/agent-factory/src/agents/scout-params.ts:12` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_ROLES
```

The agent roles a scout runs as.

<a id="interface-SCOUT_START_SCHEMA"></a>

**`SCOUT_START_SCHEMA`** · `packages/agent-factory/src/agents/scout-params.ts:33` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_START_SCHEMA
```

The schema of a `scouts.start` call, as its action checks it.

<a id="interface-SCOUT_TOOL_DESCRIPTION"></a>

**`SCOUT_TOOL_DESCRIPTION`** · `packages/agent-factory/src/agents/scout-params.ts:37-44` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_TOOL_DESCRIPTION
```

<a id="interface-SUPERVISOR_SCOUT_TIERS"></a>

**`SUPERVISOR_SCOUT_TIERS`** · `packages/agent-factory/src/agents/scout-params.ts:20` · constant · ×1 files · ×2 uses

```ts
export const SUPERVISOR_SCOUT_TIERS
```

The tiers the supervisor may pick for its scouts.

<a id="interface-ScoutRole"></a>

**`ScoutRole`** · `packages/agent-factory/src/agents/scout-params.ts:13` · type · ×1 files · ×6 uses

```ts
export type ScoutRole
```
