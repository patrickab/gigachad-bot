# `pi-host/src/engine/forkDefinition.ts`

Translates an agent definition into the t3 fork's stored body and reads/writes its per-thread definition store.

Reproduces harness-bridge's unexported translation so the thread setup refresh can compare and rewrite what the fork stores. Context files become inlined project_instructions blocks after the system prompt, so a context file's content is part of the stored body.

Consumes:
- fork PUT /api/gigachad/threads/<id>/agent-definition under the engine service token
- fork's stored files <stateDir>/t3/userdata/gigachad/agent-definitions/<sha256(threadId)>.json

Provides:
- forkDefinition, isSameForkDefinition, forkDefinitionStore

Invariants:
- Body must equal harness-bridge's translation for the same definition
- Only pi-bare, claude-bare and codex-bare are accepted; extras only for the pi driver
- tool browser becomes the reserved browser MCP entry t3://browser

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ForkDefinitionStore`](#interface-ForkDefinitionStore) | type | ×2 | ×2 | The fork's stored definitions of threads. | `pi-host/src/engine/forkDefinition.ts:36-41` |
| [`ForkDefinition`](#interface-ForkDefinition) | type | ×1 | ×1 | The body of the fork's agent-definition PUT, and of its stored file. | `pi-host/src/engine/forkDefinition.ts:26-33` |
| [`forkDefinition`](#interface-forkDefinition) | function | ×1 | ×1 | The fork's body for `agent` on `harness`; rejects what that harness cannot load. | `pi-host/src/engine/forkDefinition.ts:75-88` |
| [`forkDefinitionStore`](#interface-forkDefinitionStore) | function | ×1 | ×1 | The fork at `url` under the token `readToken` answers, its stored files in `directory`. | `pi-host/src/engine/forkDefinition.ts:100-134` |
| [`isSameForkDefinition`](#interface-isSameForkDefinition) | function | ×1 | ×1 | Whether the fork's stored `stored` is `built`, compared as parsed JSON with `mcpServers` in any order. | `pi-host/src/engine/forkDefinition.ts:91-97` |

<a id="interface-ForkDefinitionStore"></a>

**`ForkDefinitionStore`** · `pi-host/src/engine/forkDefinition.ts:36-41` · type · ×2 files · ×2 uses

```ts
export type ForkDefinitionStore
```

The fork's stored definitions of threads.

<a id="interface-ForkDefinition"></a>

**`ForkDefinition`** · `pi-host/src/engine/forkDefinition.ts:26-33` · type · ×1 files · ×1 uses

```ts
export type ForkDefinition
```

The body of the fork's agent-definition PUT, and of its stored file.

<a id="interface-forkDefinition"></a>

**`forkDefinition`** · `pi-host/src/engine/forkDefinition.ts:75-88` · function · ×1 files · ×1 uses

```ts
export async function forkDefinition(harness: HarnessId, agent: AgentDefinition): Promise<ForkDefinition>
```

The fork's body for `agent` on `harness`; rejects what that harness cannot load.

<a id="interface-forkDefinitionStore"></a>

**`forkDefinitionStore`** · `pi-host/src/engine/forkDefinition.ts:100-134` · function · ×1 files · ×1 uses

```ts
export function forkDefinitionStore(options: { url: string; readToken: () => Promise<string>; directory: string }): ForkDefinitionStore
```

The fork at `url` under the token `readToken` answers, its stored files in `directory`.

<a id="interface-isSameForkDefinition"></a>

**`isSameForkDefinition`** · `pi-host/src/engine/forkDefinition.ts:91-97` · function · ×1 files · ×1 uses

```ts
export function isSameForkDefinition(stored: ForkDefinition, built: ForkDefinition): boolean
```

Whether the fork's stored `stored` is `built`, compared as parsed JSON with `mcpServers` in any order.
