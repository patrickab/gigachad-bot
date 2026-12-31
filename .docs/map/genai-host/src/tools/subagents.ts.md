# `genai-host/src/tools/subagents.ts`

The `spawn_subagent` tool of app threads: a hidden session on the thread's folder for one task, over harness-bridge's…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`genai-host/src/engine/modelAliases.ts`](../engine/modelAliases.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/intercom.ts`](intercom.ts.md)

## Imported by

- [`genai-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SPAWN_SUBAGENT_TOOL_NAME`](#interface-SPAWN_SUBAGENT_TOOL_NAME) | constant | ×1 | ×2 |  | `genai-host/src/tools/subagents.ts:15` |
| [`openThreadSubagents`](#interface-openThreadSubagents) | function | ×1 | ×1 | `stateDirectory` holds the store and the reports. `hostName`: whom a thread's transcript names as a report's source. | `genai-host/src/tools/subagents.ts:63-71` |
| [`ThreadSubagents`](#interface-ThreadSubagents) | type | ×0 | ×0 |  | `genai-host/src/tools/subagents.ts:56-60` |

<a id="interface-SPAWN_SUBAGENT_TOOL_NAME"></a>

**`SPAWN_SUBAGENT_TOOL_NAME`** · `genai-host/src/tools/subagents.ts:15` · constant · ×1 files · ×2 uses

```ts
export const SPAWN_SUBAGENT_TOOL_NAME
```

<a id="interface-openThreadSubagents"></a>

**`openThreadSubagents`** · `genai-host/src/tools/subagents.ts:63-71` · function · ×1 files · ×1 uses

```ts
export async function openThreadSubagents(engine: HostEngine, stateDirectory: string, hostName: string, baseDefinition: BaseDefinition): Promise<ThreadSubagents>
```

`stateDirectory` holds the store and the reports. `hostName`: whom a thread's transcript names as a report's source.

<a id="interface-ThreadSubagents"></a>

**`ThreadSubagents`** · `genai-host/src/tools/subagents.ts:56-60` · type · ×0 files · ×0 uses

```ts
export type ThreadSubagents
```
