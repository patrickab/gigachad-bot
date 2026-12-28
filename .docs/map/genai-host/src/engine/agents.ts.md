# `genai-host/src/engine/agents.ts`

Sets up which agents a thread can be: the registry over the user's own agent files and the installed library.

Consumes:
- harness-bridge's agent registry, library and Pi agent harness
- The model lookup of modelAliases.ts and, when given, the connectors' layer kind

Provides:
- The one library instance, also used by the store's routes
- The registry, and the agent reference a request or a stored thread names

Invariants:
- A preview never opens the owner's library, so what is tried in its store stays its own
- A preview is recognised by the environment variable FACTORY_SANDBOX_ENV, set by `process_environment` in src/lib/previews/preview_runtime.py; genai-host repeats the name because it does not depend on the factory package
- A stored thread keeps the agent version it names; a request without a version takes the current one

State:
- The library instance for the process; a preview keeps its own under the tool state folder

Facts:
- A new source of agents or kind of layer is wired in `createThreadAgents`, which also plugs in the model lookup; how a model name is read is in modelAliases.ts
- The global instructions file of `piAgentHarness` follows PI_CODING_AGENT_DIR of the genai-host process

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/modelAliases.ts`](modelAliases.ts.md)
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
| [`ThreadAgent`](#interface-ThreadAgent) | type | ×1 | ×1 | The agent of a thread as the backend stores it; `name` as it was at the thread's start. | `genai-host/src/engine/agents.ts:38` |
| [`createThreadAgents`](#interface-createThreadAgents) | function | ×1 | ×1 |  | `genai-host/src/engine/agents.ts:50-60` |
| [`library`](#interface-library) | constant | ×1 | ×2 | The agents, skills and connectors installed on this machine, or in this preview. | `genai-host/src/engine/agents.ts:35` |
| [`recordedAgent`](#interface-recordedAgent) | function | ×1 | ×1 | The ref of a thread's stored agent, never a newer one; undefined without an agent. | `genai-host/src/engine/agents.ts:74-78` |
| [`requestedAgent`](#interface-requestedAgent) | function | ×1 | ×1 | The ref a request's `agent` stands for, the current one when it names no version; undefined without an agent. | `genai-host/src/engine/agents.ts:63-71` |
| [`ThreadAgentsOptions`](#interface-ThreadAgentsOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/agents.ts:40-48` |
| [`libraryDirectory`](#interface-libraryDirectory) | function | ×0 | ×0 | The folder of a preview's own library; undefined outside a preview, which means the machine's library. | `genai-host/src/engine/agents.ts:29-32` |

<a id="interface-ThreadAgent"></a>

**`ThreadAgent`** · `genai-host/src/engine/agents.ts:38` · type · ×1 files · ×1 uses

```ts
export type ThreadAgent
```

The agent of a thread as the backend stores it; `name` as it was at the thread's start.

<a id="interface-createThreadAgents"></a>

**`createThreadAgents`** · `genai-host/src/engine/agents.ts:50-60` · function · ×1 files · ×1 uses

```ts
export function createThreadAgents(options: ThreadAgentsOptions): AgentRegistry
```

<a id="interface-library"></a>

**`library`** · `genai-host/src/engine/agents.ts:35` · constant · ×1 files · ×2 uses

```ts
export const library
```

The agents, skills and connectors installed on this machine, or in this preview.

<a id="interface-recordedAgent"></a>

**`recordedAgent`** · `genai-host/src/engine/agents.ts:74-78` · function · ×1 files · ×1 uses

```ts
export function recordedAgent(agent: ThreadAgent | null | undefined): AgentRef | undefined
```

The ref of a thread's stored agent, never a newer one; undefined without an agent.

<a id="interface-requestedAgent"></a>

**`requestedAgent`** · `genai-host/src/engine/agents.ts:63-71` · function · ×1 files · ×1 uses

```ts
export async function requestedAgent(value: unknown, registry: AgentRegistry): Promise<AgentRef | undefined>
```

The ref a request's `agent` stands for, the current one when it names no version; undefined without an agent.

<a id="interface-ThreadAgentsOptions"></a>

**`ThreadAgentsOptions`** · `genai-host/src/engine/agents.ts:40-48` · type · ×0 files · ×0 uses

```ts
export type ThreadAgentsOptions
```

<a id="interface-libraryDirectory"></a>

**`libraryDirectory`** · `genai-host/src/engine/agents.ts:29-32` · function · ×0 files · ×0 uses

```ts
export function libraryDirectory(environment: NodeJS.ProcessEnv, stateDirectory: string): string | undefined
```

The folder of a preview's own library; undefined outside a preview, which means the machine's library.
