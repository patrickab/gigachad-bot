# `packages/harness-bridge/src/pi/definition.ts`

Checks whether Pi can run an agent definition exactly as written and resolves it into the parts a launch needs.

An agent definition names a session's prompt, tools, skills, MCP servers and Pi-specific extras. It is checked before a session is created or its agent changes, and resolved again at every process start, so both share one rule set. Refusing early matters because Pi drops some invalid parts silently.

Consumes:
- The harness-neutral agent definition with its Pi-specific `extras`
- The context files on disk, read anew at every resolve
- The names the session agent dir build reserves for itself

Provides:
- A resolved definition with the context files appended to the system prompt
- The labelled block of one context file, which the context breakdown also sizes
- The harness id and built-in tool list of Pi, which the package entry also publishes for the agent layers
- Refusals: `unsupported` for a built-in tool Pi lacks, `invalid_input` for everything else

Invariants:
- Settings keys that make Pi load resources (packages, extensions, skills, prompts, themes) are refused, so a session loads only its definition
- Nothing here writes to the filesystem

Facts:
- `web_fetch`, `web_search` and `browser` do not exist in Pi and are refused
- When `extras` is given, its `extensions` list is required; leaving it out is `invalid_input`
- MCP server names equal once `-` reads as `_` are refused, because Pi would drop the later server silently
- A stdio MCP command or argument that is `~` or starts with `~/` is refused, because Pi expands it and has no escape
- Unknown `extras` keys pass without an error
- The resolved built-in `tools` hold only what `toolLimit` allows, after every listed tool was still checked against Pi's; MCP and extension tools are limited by the launch arguments, not here

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/agentDir.ts`](agentDir.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](service/setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PI_BARE_HARNESS`](#interface-PI_BARE_HARNESS) | constant | ×3 | ×5 |  | `packages/harness-bridge/src/pi/definition.ts:35` |
| [`ResolvedPiDefinition`](#interface-ResolvedPiDefinition) | type | ×2 | ×4 | An agent definition as a Pi launch applies it; every check passed. | `packages/harness-bridge/src/pi/definition.ts:53-72` |
| [`resolvePiDefinition`](#interface-resolvePiDefinition) | function | ×2 | ×2 | The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly. | `packages/harness-bridge/src/pi/definition.ts:80-88` |
| [`PI_BUILTIN_TOOLS`](#interface-PI_BUILTIN_TOOLS) | constant | ×1 | ×1 | The built-in tools Pi has, under the contract's names; a tool left out has none in Pi. | `packages/harness-bridge/src/pi/definition.ts:38` |
| [`isAllowedByLimit`](#interface-isAllowedByLimit) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/definition.ts:90-93` |
| [`labelledContextBlock`](#interface-labelledContextBlock) | function | ×1 | ×1 | The context file at `path` as the contract's `&lt;project_instructions>` block, its content verbatim. | `packages/harness-bridge/src/pi/definition.ts:106-112` |
| [`validatePiDefinition`](#interface-validatePiDefinition) | function | ×1 | ×1 | Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files. | `packages/harness-bridge/src/pi/definition.ts:75-77` |

<a id="interface-PI_BARE_HARNESS"></a>

**`PI_BARE_HARNESS`** · `packages/harness-bridge/src/pi/definition.ts:35` · constant · ×3 files · ×5 uses

```ts
export const PI_BARE_HARNESS
```

<a id="interface-ResolvedPiDefinition"></a>

**`ResolvedPiDefinition`** · `packages/harness-bridge/src/pi/definition.ts:53-72` · type · ×2 files · ×4 uses

```ts
export type ResolvedPiDefinition
```

An agent definition as a Pi launch applies it; every check passed.

<a id="interface-resolvePiDefinition"></a>

**`resolvePiDefinition`** · `packages/harness-bridge/src/pi/definition.ts:80-88` · function · ×2 files · ×2 uses

```ts
export async function resolvePiDefinition(agent: AgentDefinition): Promise<ResolvedPiDefinition>
```

The parts a Pi launch passes for `agent`; rejects what Pi cannot apply exactly.

<a id="interface-PI_BUILTIN_TOOLS"></a>

**`PI_BUILTIN_TOOLS`** · `packages/harness-bridge/src/pi/definition.ts:38` · constant · ×1 files · ×1 uses

```ts
export const PI_BUILTIN_TOOLS: readonly BuiltinTool[]
```

The built-in tools Pi has, under the contract's names; a tool left out has none in Pi.

<a id="interface-isAllowedByLimit"></a>

**`isAllowedByLimit`** · `packages/harness-bridge/src/pi/definition.ts:90-93` · function · ×1 files · ×1 uses

```ts
export function isAllowedByLimit(tool: string, toolLimit: AgentDefinition["toolLimit"]): boolean
```

<a id="interface-labelledContextBlock"></a>

**`labelledContextBlock`** · `packages/harness-bridge/src/pi/definition.ts:106-112` · function · ×1 files · ×1 uses

```ts
export async function labelledContextBlock(path: string): Promise<string>
```

The context file at `path` as the contract's `<project_instructions>` block, its content verbatim.

<a id="interface-validatePiDefinition"></a>

**`validatePiDefinition`** · `packages/harness-bridge/src/pi/definition.ts:75-77` · function · ×1 files · ×1 uses

```ts
export async function validatePiDefinition(agent: AgentDefinition): Promise<void>
```

Rejects `agent` as `createSession` and `setAgent` must for `pi-bare`; reads its context files.
