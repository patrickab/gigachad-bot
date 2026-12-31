# `packages/harness-bridge/src/subagents/types.ts`

Types of the subagents (`harness-bridge/subagents`): hidden sessions a session starts for one task each, which report…

## Directory

- [`packages/harness-bridge/src/subagents/`](../subagents.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/subagents/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/subagents/report.ts`](report.ts.md)
- [`packages/harness-bridge/src/subagents/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Subagent`](#interface-Subagent) | type | ×3 | ×16 |  | `packages/harness-bridge/src/subagents/types.ts:21-38` |
| [`SubagentId`](#interface-SubagentId) | type | ×2 | ×19 |  | `packages/harness-bridge/src/subagents/types.ts:5` |
| [`SubagentRun`](#interface-SubagentRun) | type | ×2 | ×3 | What the host decides about a run; stored, so a restart goes on with the same. | `packages/harness-bridge/src/subagents/types.ts:9-17` |
| [`NewSubagent`](#interface-NewSubagent) | type | ×1 | ×1 |  | `packages/harness-bridge/src/subagents/types.ts:19` |
| [`SubagentState`](#interface-SubagentState) | type | ×1 | ×0 |  | `packages/harness-bridge/src/subagents/types.ts:6` |
| [`Subagents`](#interface-Subagents) | interface | ×1 | ×1 |  | `packages/harness-bridge/src/subagents/types.ts:40-61` |

<a id="interface-Subagent"></a>

**`Subagent`** · `packages/harness-bridge/src/subagents/types.ts:21-38` · type · ×3 files · ×16 uses

```ts
export type Subagent
```

<a id="interface-SubagentId"></a>

**`SubagentId`** · `packages/harness-bridge/src/subagents/types.ts:5` · type · ×2 files · ×19 uses

```ts
export type SubagentId
```

<a id="interface-SubagentRun"></a>

**`SubagentRun`** · `packages/harness-bridge/src/subagents/types.ts:9-17` · type · ×2 files · ×3 uses

```ts
export type SubagentRun
```

What the host decides about a run; stored, so a restart goes on with the same.

<a id="interface-NewSubagent"></a>

**`NewSubagent`** · `packages/harness-bridge/src/subagents/types.ts:19` · type · ×1 files · ×1 uses

```ts
export type NewSubagent
```

<a id="interface-SubagentState"></a>

**`SubagentState`** · `packages/harness-bridge/src/subagents/types.ts:6` · type · ×1 files · ×0 uses

```ts
export type SubagentState
```

<a id="interface-Subagents"></a>

**`Subagents`** · `packages/harness-bridge/src/subagents/types.ts:40-61` · interface · ×1 files · ×1 uses

```ts
export interface Subagents
```
