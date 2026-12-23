# `packages/harness-bridge/src/pi/definition.ts`

Validates a definition for pi-bare and resolves it into the prompt, tools, skills, MCP servers and extras for a launch.

createSession and setAgent validate through it before anything changes; launch resolves the stored definition again at every start so both share one rule set.

Consumes:
- agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry from the contract
- BUILT_AGENT_DIR_NAMES from agentDir.ts

Provides:
- PI_BARE_HARNESS, validatePiDefinition, resolvePiDefinition, labelledContextBlock, ResolvedPiDefinition

Invariants:
- Nothing here writes to the filesystem
- Unknown extras keys pass

Facts:
- Refuses agentDirEntries / agentDirFiles at or under names agentDir.ts builds itself (e.g. mcp.json)

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](service/setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](service/usageMeters.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PI_BARE_HARNESS`](#interface-PI_BARE_HARNESS) | constant | ×3 | ×5 |  | `packages/harness-bridge/src/pi/definition.ts:34` |
| [`ResolvedPiDefinition`](#interface-ResolvedPiDefinition) | type | ×2 | ×3 | An agent definition as a Pi launch applies it; every check passed. | `packages/harness-bridge/src/pi/definition.ts:49-66` |
| [`validatePiDefinition`](#interface-validatePiDefinition) | function | ×2 | ×2 | Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files. | `packages/harness-bridge/src/pi/definition.ts:69-71` |
| [`labelledContextBlock`](#interface-labelledContextBlock) | function | ×1 | ×1 | The context file at `path` as the contract's `&lt;project_instructions>` block, its content verbatim. | `packages/harness-bridge/src/pi/definition.ts:95-101` |
| [`resolvePiDefinition`](#interface-resolvePiDefinition) | function | ×1 | ×1 | The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly. | `packages/harness-bridge/src/pi/definition.ts:74-82` |

<a id="interface-PI_BARE_HARNESS"></a>

**`PI_BARE_HARNESS`** · `packages/harness-bridge/src/pi/definition.ts:34` · constant · ×3 files · ×5 uses

```ts
export const PI_BARE_HARNESS
```

<a id="interface-ResolvedPiDefinition"></a>

**`ResolvedPiDefinition`** · `packages/harness-bridge/src/pi/definition.ts:49-66` · type · ×2 files · ×3 uses

```ts
export type ResolvedPiDefinition
```

An agent definition as a Pi launch applies it; every check passed.

<a id="interface-validatePiDefinition"></a>

**`validatePiDefinition`** · `packages/harness-bridge/src/pi/definition.ts:69-71` · function · ×2 files · ×2 uses

```ts
export async function validatePiDefinition(agent: AgentDefinition): Promise<void>
```

Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files.

<a id="interface-labelledContextBlock"></a>

**`labelledContextBlock`** · `packages/harness-bridge/src/pi/definition.ts:95-101` · function · ×1 files · ×1 uses

```ts
export async function labelledContextBlock(path: string): Promise<string>
```

The context file at `path` as the contract's `<project_instructions>` block, its content verbatim.

<a id="interface-resolvePiDefinition"></a>

**`resolvePiDefinition`** · `packages/harness-bridge/src/pi/definition.ts:74-82` · function · ×1 files · ×1 uses

```ts
export async function resolvePiDefinition(agent: AgentDefinition): Promise<ResolvedPiDefinition>
```

The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly.
