# `packages/harness-bridge/src/subagents/index.ts`

Package entry `harness-bridge/subagents`: a session starts hidden sessions for one task each. They queue per parent,…

## Directory

- [`packages/harness-bridge/src/subagents/`](../subagents.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/subagents/report.ts`](report.ts.md)
- [`packages/harness-bridge/src/subagents/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewSubagent`](types.ts.md#interface-NewSubagent) | re-export | ×0 | ×0 | from packages/harness-bridge/src/subagents/types.ts | `packages/harness-bridge/src/subagents/index.ts:12` |
| [`RUNNING_LIMIT`](#interface-RUNNING_LIMIT) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/subagents/index.ts:14` |
| [`Subagent`](types.ts.md#interface-Subagent) | re-export | ×0 | ×0 | from packages/harness-bridge/src/subagents/types.ts | `packages/harness-bridge/src/subagents/index.ts:12` |
| [`SubagentEngine`](#interface-SubagentEngine) | type | ×0 | ×0 |  | `packages/harness-bridge/src/subagents/index.ts:21-24` |
| [`SubagentId`](types.ts.md#interface-SubagentId) | re-export | ×0 | ×0 | from packages/harness-bridge/src/subagents/types.ts | `packages/harness-bridge/src/subagents/index.ts:12` |
| [`SubagentRun`](types.ts.md#interface-SubagentRun) | re-export | ×0 | ×0 | from packages/harness-bridge/src/subagents/types.ts | `packages/harness-bridge/src/subagents/index.ts:12` |
| [`SubagentState`](types.ts.md#interface-SubagentState) | re-export | ×0 | ×0 | from packages/harness-bridge/src/subagents/types.ts | `packages/harness-bridge/src/subagents/index.ts:12` |
| [`Subagents`](types.ts.md#interface-Subagents) | re-export | ×0 | ×0 | from packages/harness-bridge/src/subagents/types.ts | `packages/harness-bridge/src/subagents/index.ts:12` |
| [`openSubagents`](#interface-openSubagents) | function | ×0 | ×0 | Opens the subagents of one store and goes on with those a closed or crashed host left unfinished. | `packages/harness-bridge/src/subagents/index.ts:38-358` |

<a id="interface-NewSubagent"></a>

**`NewSubagent`** · `packages/harness-bridge/src/subagents/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md#interface-NewSubagent)

<a id="interface-RUNNING_LIMIT"></a>

**`RUNNING_LIMIT`** · `packages/harness-bridge/src/subagents/index.ts:14` · constant · ×0 files · ×0 uses

```ts
export const RUNNING_LIMIT
```

<a id="interface-Subagent"></a>

**`Subagent`** · `packages/harness-bridge/src/subagents/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md#interface-Subagent)

<a id="interface-SubagentEngine"></a>

**`SubagentEngine`** · `packages/harness-bridge/src/subagents/index.ts:21-24` · type · ×0 files · ×0 uses

```ts
export type SubagentEngine
```

<a id="interface-SubagentId"></a>

**`SubagentId`** · `packages/harness-bridge/src/subagents/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md#interface-SubagentId)

<a id="interface-SubagentRun"></a>

**`SubagentRun`** · `packages/harness-bridge/src/subagents/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md#interface-SubagentRun)

<a id="interface-SubagentState"></a>

**`SubagentState`** · `packages/harness-bridge/src/subagents/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md#interface-SubagentState)

<a id="interface-Subagents"></a>

**`Subagents`** · `packages/harness-bridge/src/subagents/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md#interface-Subagents)

<a id="interface-openSubagents"></a>

**`openSubagents`** · `packages/harness-bridge/src/subagents/index.ts:38-358` · function · ×0 files · ×0 uses

```ts
export async function openSubagents(options: {
  engine: SubagentEngine;
  statePath: string;
  reportsDirectory: string;
  hostName: string;
  retryIntervalMs?: number;
}): Promise<Subagents>
```

Opens the subagents of one store and goes on with those a closed or crashed host left unfinished.
- `statePath`: the store's file; `reportsDirectory`: where whole reports are written
- `hostName`: who the parent's transcript names as the source of a report
- Rejects when the store cannot be read or another process holds it
