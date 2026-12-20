# `src/t3/agentDefinition.ts`

Decides whether the fork can honour an agent definition, translates it to the fork's body and PUTs it for a thread id.

Maps bare harness ids to driver kinds, translates tool names and extras, reads context files into path-labelled blocks of the system prompt, and stores the body through the fork's PUT route; remembers PUT definitions per connection (ThreadDefinitions, lines 126-158) so a fork can copy the source's.

Consumes:
- HTTP PUT /api/gigachad/threads/<encodeURIComponent(threadId)>/agent-definition: 204 on success, 400 body {error, detail} on refusal
- The context files of the definition, read as UTF-8 from the adapter's filesystem
- agentDirEntryIssue from harness-bridge

Provides:
- isBareHarness
- translateDefinition (async)
- ThreadDefinitions (put, copy)
- T3AgentDefinition

Invariants:
- Only pi-bare, claude-bare and codex-bare are bare harnesses
- The definition may be PUT before the thread exists
- The built-in tool browser becomes the MCP entry { name: browser, url: t3://browser } on pi and claudeAgent only; codex-bare rejects it unsupported, field tools
- The body's systemPrompt is the definition's prompt then one <project_instructions path=...> block per context file, joined by a blank line; the body's contextFiles is always empty
- A relative or unreadable context file path rejects invalid_input before anything reaches the fork
- Pi extras.agentDirEntries that is no list of strings or holds an invalid entry fails invalid_input before anything reaches the fork

State:
- ThreadDefinitions.byThreadId (line 127): in-memory Map of the definitions this connection PUT, lost with the connection

Facts:
- The fork has only the PUT route; there is no GET to read a definition back, so a session not created through this connection has no known definition and copy() rejects unsupported
- A consumer MCP server named browser collides with the reserved entry; the fork refuses the PUT (400 -> invalid_input)
- Context files are read once at translation; a later edit reaches new sessions only

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadDefinitions`](#interface-ThreadDefinitions) | class | ×3 | ×4 | The definitions this connection PUT to the fork, by thread id. | `src/t3/agentDefinition.ts:132-164` |
| [`translateDefinition`](#interface-translateDefinition) | function | ×2 | ×2 | The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly. | `src/t3/agentDefinition.ts:96-114` |
| [`isBareHarness`](#interface-isBareHarness) | function | ×1 | ×1 | Whether the fork launches `harness` bare, so a session can be created on it. | `src/t3/agentDefinition.ts:91-93` |
| [`T3AgentDefinition`](#interface-T3AgentDefinition) | type | ×0 | ×0 | The body of the fork's agent-definition PUT. | `src/t3/agentDefinition.ts:81-88` |

<a id="interface-ThreadDefinitions"></a>

**`ThreadDefinitions`** · `src/t3/agentDefinition.ts:132-164` · class · ×3 files · ×4 uses

```ts
export class ThreadDefinitions
```

The definitions this connection PUT to the fork, by thread id.

<a id="interface-translateDefinition"></a>

**`translateDefinition`** · `src/t3/agentDefinition.ts:96-114` · function · ×2 files · ×2 uses

```ts
export async function translateDefinition(harness: HarnessId, agent: AgentDefinition): Promise<T3AgentDefinition>
```

The fork's body for `agent` on `harness`; rejects what that harness cannot load exactly.

<a id="interface-isBareHarness"></a>

**`isBareHarness`** · `src/t3/agentDefinition.ts:91-93` · function · ×1 files · ×1 uses

```ts
export function isBareHarness(harness: HarnessId): boolean
```

Whether the fork launches `harness` bare, so a session can be created on it.

<a id="interface-T3AgentDefinition"></a>

**`T3AgentDefinition`** · `src/t3/agentDefinition.ts:81-88` · type · ×0 files · ×0 uses

```ts
export type T3AgentDefinition
```

The body of the fork's agent-definition PUT.
