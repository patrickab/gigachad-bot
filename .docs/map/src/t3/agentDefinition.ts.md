# `src/t3/agentDefinition.ts`

Decides whether the fork can honour an agent definition, translates it to the fork's body and PUTs it for a thread id.

Maps bare harness ids to driver kinds, translates tool names and extras, reads context files into path-labelled blocks of the system prompt, and stores the body through the fork's PUT route. Remembers PUT definitions per connection (ThreadDefinitions), with a gated session's tool gate, so a fork can copy the source's, setAgent can replace it with the gate kept, and the context breakdown can estimate the parts the body was made from.

Consumes:
- HTTP PUT /api/gigachad/threads/<encodeURIComponent(threadId)>/agent-definition: 204 on success, 400 body {error, detail} on refusal
- The context files of the definition, read as UTF-8 from the adapter's filesystem
- agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry from harness-bridge
- ToolGate type from runHooks.ts

Provides:
- isBareHarness, driverKindOf
- translateDefinition (async)
- ThreadDefinitions (put with optional tool gate, heldToolGateOf, copy, held); heldToolGateOf is the gate this connection PUT, distinct from runHooks.toolGateOf, which derives a gate from hooks
- T3AgentDefinition
- HeldDefinition: the consumer's system prompt, tools, skills, MCP servers and each context file's path with its labelled block

Invariants:
- Only pi-bare, claude-bare and codex-bare are bare harnesses
- The definition may be PUT before the thread exists; a PUT for an existing thread replaces the held definition and its tool gate (none when put without one)
- The built-in tool browser becomes the MCP entry { name: browser, url: t3://browser } on pi and claudeAgent only; codex-bare rejects it unsupported, field tools
- The body's systemPrompt is the definition's prompt then one <project_instructions path=...> block per context file, joined by a blank line; the body's contextFiles is always empty
- A relative or unreadable context file path rejects invalid_input before anything reaches the fork
- Invalid Pi extras.agentDirEntries or agentDirFiles fail invalid_input before anything reaches the fork
- held() finds the parts only for the body object translateDefinition returned (WeakMap keyed by that object)
- Held state changes only after the fork answered 204

State:
- ThreadDefinitions.byThreadId and toolGateByThreadId: in-memory Maps of this connection's PUTs, lost with the connection
- Module-level WeakMap from each translated body to its HeldDefinition

Facts:
- The fork has only the PUT route; a session not created through this connection has no known definition and copy() rejects unsupported
- copy() gives the target the source's tool gate too
- A consumer MCP server named browser collides with the reserved entry; the fork refuses the PUT (400 -> invalid_input)
- Context files are read once at translation; a later edit reaches new sessions (or a later setAgent) only

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/sessionSetup.ts`](sessionSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadDefinitions`](#interface-ThreadDefinitions) | class | ×5 | ×7 | The definitions this connection PUT to the fork, by thread id, each with the tool gate it was built with. | `src/t3/agentDefinition.ts:160-206` |
| [`translateDefinition`](#interface-translateDefinition) | function | ×3 | ×3 | The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly. | `src/t3/agentDefinition.ts:116-142` |
| [`HeldDefinition`](#interface-HeldDefinition) | type | ×1 | ×1 | The definition parts a body was made from, each context file as the labelled block the harness gets. | `src/t3/agentDefinition.ts:98-100` |
| [`driverKindOf`](#interface-driverKindOf) | function | ×1 | ×1 | The driver that runs `harness` bare; `undefined` for a harness the fork does not launch bare. | `src/t3/agentDefinition.ts:106-108` |
| [`isBareHarness`](#interface-isBareHarness) | function | ×1 | ×1 | Whether the fork launches `harness` bare, so a session can be created on it. | `src/t3/agentDefinition.ts:111-113` |
| [`T3AgentDefinition`](#interface-T3AgentDefinition) | type | ×0 | ×0 | The body of the fork's agent-definition PUT. | `src/t3/agentDefinition.ts:88-95` |

<a id="interface-ThreadDefinitions"></a>

**`ThreadDefinitions`** · `src/t3/agentDefinition.ts:160-206` · class · ×5 files · ×7 uses

```ts
export class ThreadDefinitions
```

The definitions this connection PUT to the fork, by thread id, each with the tool gate it was built with.

<a id="interface-translateDefinition"></a>

**`translateDefinition`** · `src/t3/agentDefinition.ts:116-142` · function · ×3 files · ×3 uses

```ts
export async function translateDefinition(harness: HarnessId, agent: AgentDefinition): Promise<T3AgentDefinition>
```

The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly.

<a id="interface-HeldDefinition"></a>

**`HeldDefinition`** · `src/t3/agentDefinition.ts:98-100` · type · ×1 files · ×1 uses

```ts
export type HeldDefinition
```

The definition parts a body was made from, each context file as the labelled block the harness gets.

<a id="interface-driverKindOf"></a>

**`driverKindOf`** · `src/t3/agentDefinition.ts:106-108` · function · ×1 files · ×1 uses

```ts
export function driverKindOf(harness: HarnessId): DriverKind | undefined
```

The driver that runs `harness` bare; `undefined` for a harness the fork does not launch bare.

<a id="interface-isBareHarness"></a>

**`isBareHarness`** · `src/t3/agentDefinition.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function isBareHarness(harness: HarnessId): boolean
```

Whether the fork launches `harness` bare, so a session can be created on it.

<a id="interface-T3AgentDefinition"></a>

**`T3AgentDefinition`** · `src/t3/agentDefinition.ts:88-95` · type · ×0 files · ×0 uses

```ts
export type T3AgentDefinition
```

The body of the fork's agent-definition PUT.
