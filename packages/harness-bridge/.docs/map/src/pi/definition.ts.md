# `src/pi/definition.ts`

Decides whether Pi can apply an agent definition and resolves it into the parts a Pi launch passes.

Run by createSession and setAgent (validation) and by launch.ts at every Pi start (resolution), so both share one rule set. Reads each context file on every resolve and embeds it as a `<project_instructions path>` block after the system prompt.

Consumes:
- AgentDefinition, PiExtras validators (agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry) from src/contract.ts
- BUILT_AGENT_DIR_NAMES from agentDir.ts

Provides:
- resolvePiDefinition, validatePiDefinition, labelledContextBlock, PI_BARE_HARNESS, ResolvedPiDefinition

Invariants:
- a built-in tool Pi lacks (web_fetch, web_search, browser) is `unsupported` field `tools`; every other refusal is `invalid_input`
- MCP server names must match Pi's `[A-Za-z0-9_-]+`; two names equal once `-` reads as `_` (exact duplicates included) are refused, since Pi drops such servers silently after start
- MCP servers with a command/argument equal to `~` or starting `~/` are refused (Pi expands them and has no escape)
- settingsKeys must not hold packages, extensions, skills, prompts or themes
- extras.codemode must be a boolean when present, else `invalid_input`; absent resolves to `isCodemodeEnabled: false`
- extras.idleCommand is validated but nothing in src/pi reads it from the resolved definition

Facts:
- Pi's built-in tools carry the contract's names: a tool Pi has passes under its own name
- `isCodemodeEnabled` is read by launch.ts to load builtin:codemode and select +codemode
- Duplicates logic of src/t3/agentDefinition.ts (context block, entries/files validators, unappliedField), which it says it ports and does not import

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/agentDir.ts`](agentDir.ts.md)

## Imported by

- [`src/pi/agentDir.ts`](agentDir.ts.md)
- [`src/pi/launch.ts`](launch.ts.md)
- [`src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`src/pi/service/setAgent.ts`](service/setAgent.ts.md)
- [`src/pi/service/usageMeters.ts`](service/usageMeters.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PI_BARE_HARNESS`](#interface-PI_BARE_HARNESS) | constant | ×3 | ×5 |  | `src/pi/definition.ts:34` |
| [`ResolvedPiDefinition`](#interface-ResolvedPiDefinition) | type | ×2 | ×3 | An agent definition as a Pi launch applies it; every check passed. | `src/pi/definition.ts:49-66` |
| [`validatePiDefinition`](#interface-validatePiDefinition) | function | ×2 | ×2 | Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files. | `src/pi/definition.ts:69-71` |
| [`labelledContextBlock`](#interface-labelledContextBlock) | function | ×1 | ×1 | The context file at `path` as the contract's `&lt;project_instructions>` block, its content verbatim. | `src/pi/definition.ts:95-101` |
| [`resolvePiDefinition`](#interface-resolvePiDefinition) | function | ×1 | ×1 | The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly. | `src/pi/definition.ts:74-82` |

<a id="interface-PI_BARE_HARNESS"></a>

**`PI_BARE_HARNESS`** · `src/pi/definition.ts:34` · constant · ×3 files · ×5 uses

```ts
export const PI_BARE_HARNESS
```

<a id="interface-ResolvedPiDefinition"></a>

**`ResolvedPiDefinition`** · `src/pi/definition.ts:49-66` · type · ×2 files · ×3 uses

```ts
export type ResolvedPiDefinition
```

An agent definition as a Pi launch applies it; every check passed.

<a id="interface-validatePiDefinition"></a>

**`validatePiDefinition`** · `src/pi/definition.ts:69-71` · function · ×2 files · ×2 uses

```ts
export async function validatePiDefinition(agent: AgentDefinition): Promise<void>
```

Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files.

<a id="interface-labelledContextBlock"></a>

**`labelledContextBlock`** · `src/pi/definition.ts:95-101` · function · ×1 files · ×1 uses

```ts
export async function labelledContextBlock(path: string): Promise<string>
```

The context file at `path` as the contract's `<project_instructions>` block, its content verbatim.

<a id="interface-resolvePiDefinition"></a>

**`resolvePiDefinition`** · `src/pi/definition.ts:74-82` · function · ×1 files · ×1 uses

```ts
export async function resolvePiDefinition(agent: AgentDefinition): Promise<ResolvedPiDefinition>
```

The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly.
