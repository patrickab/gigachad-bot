# `packages/harness-bridge/src/t3/agentDefinition.ts`

Decides whether the t3 fork can honour an agent definition and translates and holds it per thread.

Only the bare instances (pi-bare, claude-bare, codex-bare) load exactly a thread's definition. The definition becomes the fork's body (own tool names per driver, extras under the driver key, context files as labelled blocks) and is PUT per thread id.

Consumes:
- AgentDefinition and PiExtras validators from the contract

Provides:
- translateDefinition, ThreadDefinitions, driverKindOf, isBareHarness, T3AgentDefinition, HeldDefinition

Invariants:
- A held body object must stay the one translateDefinition returned
- Fork has no read-back, so each connection keeps what it PUT

Facts:
- Per-harness tables DRIVER_KIND_BY_BARE_HARNESS, TOOL_NAMES_BY_DRIVER, EXTRAS_KEY_BY_DRIVER, BROWSER_DRIVERS are the place a new t3 harness is added besides the UNPROVEN tables of ~9 group files
- labelledContextBlock, escapedPathAttribute, validAgentDirEntries, the agentDirFiles check, isJsonObject and the systemPrompt join repeat pi/definition.ts

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`packages/harness-bridge/src/t3/sessionSetup.ts`](sessionSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadDefinitions`](#interface-ThreadDefinitions) | class | ×5 | ×7 | The definitions this connection PUT to the fork, by thread id, each with the tool gate it was built with. | `packages/harness-bridge/src/t3/agentDefinition.ts:160-206` |
| [`translateDefinition`](#interface-translateDefinition) | function | ×3 | ×3 | The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly. | `packages/harness-bridge/src/t3/agentDefinition.ts:116-142` |
| [`HeldDefinition`](#interface-HeldDefinition) | type | ×1 | ×1 | The definition parts a body was made from, each context file as the labelled block the harness gets. | `packages/harness-bridge/src/t3/agentDefinition.ts:98-100` |
| [`driverKindOf`](#interface-driverKindOf) | function | ×1 | ×1 | The driver that runs `harness` bare; `undefined` for a harness the fork does not launch bare. | `packages/harness-bridge/src/t3/agentDefinition.ts:106-108` |
| [`isBareHarness`](#interface-isBareHarness) | function | ×1 | ×1 | Whether the fork launches `harness` bare, so a session can be created on it. | `packages/harness-bridge/src/t3/agentDefinition.ts:111-113` |
| [`T3AgentDefinition`](#interface-T3AgentDefinition) | type | ×0 | ×0 | The body of the fork's agent-definition PUT. | `packages/harness-bridge/src/t3/agentDefinition.ts:88-95` |

<a id="interface-ThreadDefinitions"></a>

**`ThreadDefinitions`** · `packages/harness-bridge/src/t3/agentDefinition.ts:160-206` · class · ×5 files · ×7 uses

```ts
export class ThreadDefinitions
```

The definitions this connection PUT to the fork, by thread id, each with the tool gate it was built with.

<a id="interface-translateDefinition"></a>

**`translateDefinition`** · `packages/harness-bridge/src/t3/agentDefinition.ts:116-142` · function · ×3 files · ×3 uses

```ts
export async function translateDefinition(harness: HarnessId, agent: AgentDefinition): Promise<T3AgentDefinition>
```

The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly.

<a id="interface-HeldDefinition"></a>

**`HeldDefinition`** · `packages/harness-bridge/src/t3/agentDefinition.ts:98-100` · type · ×1 files · ×1 uses

```ts
export type HeldDefinition
```

The definition parts a body was made from, each context file as the labelled block the harness gets.

<a id="interface-driverKindOf"></a>

**`driverKindOf`** · `packages/harness-bridge/src/t3/agentDefinition.ts:106-108` · function · ×1 files · ×1 uses

```ts
export function driverKindOf(harness: HarnessId): DriverKind | undefined
```

The driver that runs `harness` bare; `undefined` for a harness the fork does not launch bare.

<a id="interface-isBareHarness"></a>

**`isBareHarness`** · `packages/harness-bridge/src/t3/agentDefinition.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function isBareHarness(harness: HarnessId): boolean
```

Whether the fork launches `harness` bare, so a session can be created on it.

<a id="interface-T3AgentDefinition"></a>

**`T3AgentDefinition`** · `packages/harness-bridge/src/t3/agentDefinition.ts:88-95` · type · ×0 files · ×0 uses

```ts
export type T3AgentDefinition
```

The body of the fork's agent-definition PUT.
