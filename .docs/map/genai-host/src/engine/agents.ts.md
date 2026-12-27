# `genai-host/src/engine/agents.ts`

Sets up which agents a thread can be: the registry over the user's own agent files and the installed library.

Consumes:
- harness-bridge's agent registry, library and Pi agent harness
- The model aliases of `modelAliases.ts` and, when given, the connectors' layer kind

Provides:
- The one library instance, also used by the store's routes
- The registry, and the agent reference a request or a stored thread names

Invariants:
- A stored thread keeps the agent version it names; only a request without a version takes the current one

State:
- The library instance for the process; a preview keeps its own under the tool state directory

Facts:
- A preview is detected by its pinned model or its own-threads file, not by a preview marker

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/modelAliases.ts`](modelAliases.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/process.ts`](../tools/process.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadAgent`](#interface-ThreadAgent) | type | ×1 | ×1 | The agent of a thread as the backend stores it; `name` as it was at the thread's start. | `genai-host/src/engine/agents.ts:55` |
| [`createThreadAgents`](#interface-createThreadAgents) | function | ×1 | ×1 |  | `genai-host/src/engine/agents.ts:70-80` |
| [`library`](#interface-library) | constant | ×1 | ×2 | The agents, skills and connectors installed on this machine, or in this preview; nothing is read until asked. | `genai-host/src/engine/agents.ts:50-52` |
| [`recordedAgent`](#interface-recordedAgent) | function | ×1 | ×1 | The ref of a thread's stored agent, never a newer one; undefined without an agent. | `genai-host/src/engine/agents.ts:94-97` |
| [`requestedAgent`](#interface-requestedAgent) | function | ×1 | ×1 | The ref a request's `agent` stands for, the current one when it names no version; undefined without an agent. | `genai-host/src/engine/agents.ts:83-91` |
| [`ThreadAgentsOptions`](#interface-ThreadAgentsOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/agents.ts:57-68` |
| [`libraryDirectory`](#interface-libraryDirectory) | function | ×0 | ×0 | Where a preview's genai-host keeps its own library; undefined: the machine's. | `genai-host/src/engine/agents.ts:40-47` |

<a id="interface-ThreadAgent"></a>

**`ThreadAgent`** · `genai-host/src/engine/agents.ts:55` · type · ×1 files · ×1 uses

```ts
export type ThreadAgent
```

The agent of a thread as the backend stores it; `name` as it was at the thread's start.

<a id="interface-createThreadAgents"></a>

**`createThreadAgents`** · `genai-host/src/engine/agents.ts:70-80` · function · ×1 files · ×1 uses

```ts
export function createThreadAgents(options: ThreadAgentsOptions): AgentRegistry
```

<a id="interface-library"></a>

**`library`** · `genai-host/src/engine/agents.ts:50-52` · constant · ×1 files · ×2 uses

```ts
export const library
```

The agents, skills and connectors installed on this machine, or in this preview; nothing is read until asked.

<a id="interface-recordedAgent"></a>

**`recordedAgent`** · `genai-host/src/engine/agents.ts:94-97` · function · ×1 files · ×1 uses

```ts
export function recordedAgent(agent: ThreadAgent | null | undefined): AgentRef | undefined
```

The ref of a thread's stored agent, never a newer one; undefined without an agent.

<a id="interface-requestedAgent"></a>

**`requestedAgent`** · `genai-host/src/engine/agents.ts:83-91` · function · ×1 files · ×1 uses

```ts
export async function requestedAgent(value: unknown, registry: AgentRegistry): Promise<AgentRef | undefined>
```

The ref a request's `agent` stands for, the current one when it names no version; undefined without an agent.

<a id="interface-ThreadAgentsOptions"></a>

**`ThreadAgentsOptions`** · `genai-host/src/engine/agents.ts:57-68` · type · ×0 files · ×0 uses

```ts
export type ThreadAgentsOptions
```

<a id="interface-libraryDirectory"></a>

**`libraryDirectory`** · `genai-host/src/engine/agents.ts:40-47` · function · ×0 files · ×0 uses

```ts
export function libraryDirectory(
  previewModel: string | undefined,
  ownThreadsFile: string | undefined,
  stateDirectory: string,
): string | undefined
```

Where a preview's genai-host keeps its own library; undefined: the machine's.
