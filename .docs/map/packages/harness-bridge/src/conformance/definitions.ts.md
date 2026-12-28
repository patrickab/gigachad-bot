# `packages/harness-bridge/src/conformance/definitions.ts`

Conformance tests that a session's harness starts with the agent definition it was created from.

An agent definition is the system prompt, tools, MCP servers, skills and context files of a session. Each part but the tools gets a unique marker that the harness must report back; tools are checked by the harness's names for them. The marked definition and its checks are shared with the suite that replaces a session's definition.

Consumes:
- The subject's `loadedDefinition` scenario: one assistant message holding what the harness process was started with, as JSON
- The subject's tool names, `extras` and `readsPiExtras`, which decide what must be refused
- For the tool limit check: `subject.toolLimit`, the tool names `read` and `bash`, and a tool server of the suite's own

Provides:
- Proof that system prompt and context files reach the harness as one text, each file in a labelled `<project_instructions path>` block in definition order
- Proof that a refused definition leaves no session in the workspace
- The marked definition, its check and the lists of refused parts, for suites that set a definition another way
- Proof that a `toolLimit` given by `createSession` or `setAgent` leaves exactly the allowed tools of built-in, MCP and extras origin, on a harness declaring `toolLimit`

Invariants:
- The text the suite expects for labelled context files must match what the engines build, separators included; a change of that format changes both

State:
- Skill and context files in a temp directory, removed after the suite

Facts:
- All tools the harness names but the last are put in the definition: the last one proves that an unlisted tool stays off
- `browser` is missing from the tool list on purpose: it is the engine's own tool, not the harness's
- The path and key checks on `agentDirEntries` and `agentDirFiles` run only for subjects whose extras are Pi's
- The tool limit check throws, not skips, when a harness declaring `toolLimit` has a subject without `toolLimit`, `read` or `bash`

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/conformance/setAgent.ts`](setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILTIN_TOOLS`](#interface-BUILTIN_TOOLS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/definitions.ts:30-41` |
| [`INVALID_AGENT_DIR_ENTRIES`](#interface-INVALID_AGENT_DIR_ENTRIES) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/definitions.ts:42` |
| [`INVALID_AGENT_DIR_FILES_EXTRAS`](#interface-INVALID_AGENT_DIR_FILES_EXTRAS) | constant | ×1 | ×1 | Pi extras fields each holding one invalid `agentDirFiles` key; the last one's key equals its `agentDirEntries` entry. | `packages/harness-bridge/src/conformance/definitions.ts:44-47` |
| [`MarkedDefinition`](#interface-MarkedDefinition) | type | ×1 | ×2 | A definition whose every part carries a marker the harness must report back. | `packages/harness-bridge/src/conformance/definitions.ts:51-58` |
| [`UNTAKEN_EXTRAS`](#interface-UNTAKEN_EXTRAS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/definitions.ts:48` |
| [`expectLoadedDefinition`](#interface-expectLoadedDefinition) | function | ×1 | ×4 | Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool. | `packages/harness-bridge/src/conformance/definitions.ts:205-210` |
| [`registerDefinitionSuite`](#interface-registerDefinitionSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/definitions.ts:60-183` |
| [`runLoadedDefinitionTurn`](#interface-runLoadedDefinitionTurn) | function | ×1 | ×1 | Runs the subject's `loadedDefinition()` turn on `session` and parses its one assistant message. | `packages/harness-bridge/src/conformance/definitions.ts:191-202` |
| [`writeMarkedDefinition`](#interface-writeMarkedDefinition) | function | ×1 | ×1 | Writes a skill and two context files under `directory` and answers a definition using them, each part marked. | `packages/harness-bridge/src/conformance/definitions.ts:213-255` |

<a id="interface-BUILTIN_TOOLS"></a>

**`BUILTIN_TOOLS`** · `packages/harness-bridge/src/conformance/definitions.ts:30-41` · constant · ×1 files · ×1 uses

```ts
export const BUILTIN_TOOLS
```

<a id="interface-INVALID_AGENT_DIR_ENTRIES"></a>

**`INVALID_AGENT_DIR_ENTRIES`** · `packages/harness-bridge/src/conformance/definitions.ts:42` · constant · ×1 files · ×1 uses

```ts
export const INVALID_AGENT_DIR_ENTRIES
```

<a id="interface-INVALID_AGENT_DIR_FILES_EXTRAS"></a>

**`INVALID_AGENT_DIR_FILES_EXTRAS`** · `packages/harness-bridge/src/conformance/definitions.ts:44-47` · constant · ×1 files · ×1 uses

```ts
export const INVALID_AGENT_DIR_FILES_EXTRAS: { [key: string]: Json }[]
```

Pi extras fields each holding one invalid `agentDirFiles` key; the last one's key equals its `agentDirEntries` entry.

<a id="interface-MarkedDefinition"></a>

**`MarkedDefinition`** · `packages/harness-bridge/src/conformance/definitions.ts:51-58` · type · ×1 files · ×2 uses

```ts
export type MarkedDefinition
```

A definition whose every part carries a marker the harness must report back.

<a id="interface-UNTAKEN_EXTRAS"></a>

**`UNTAKEN_EXTRAS`** · `packages/harness-bridge/src/conformance/definitions.ts:48` · constant · ×1 files · ×1 uses

```ts
export const UNTAKEN_EXTRAS
```

<a id="interface-expectLoadedDefinition"></a>

**`expectLoadedDefinition`** · `packages/harness-bridge/src/conformance/definitions.ts:205-210` · function · ×1 files · ×4 uses

```ts
export function expectLoadedDefinition(loaded: LoadedDefinition, definition: MarkedDefinition): void
```

Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool.

<a id="interface-registerDefinitionSuite"></a>

**`registerDefinitionSuite`** · `packages/harness-bridge/src/conformance/definitions.ts:60-183` · function · ×1 files · ×1 uses

```ts
export function registerDefinitionSuite(subject: ConformanceSubject): void
```

<a id="interface-runLoadedDefinitionTurn"></a>

**`runLoadedDefinitionTurn`** · `packages/harness-bridge/src/conformance/definitions.ts:191-202` · function · ×1 files · ×1 uses

```ts
export async function runLoadedDefinitionTurn(
  engine: Engine,
  subject: ConformanceSubject,
  session: SessionId,
): Promise<LoadedDefinition>
```

Runs the subject's `loadedDefinition()` turn on `session` and parses its one assistant message.

<a id="interface-writeMarkedDefinition"></a>

**`writeMarkedDefinition`** · `packages/harness-bridge/src/conformance/definitions.ts:213-255` · function · ×1 files · ×1 uses

```ts
export async function writeMarkedDefinition(subject: ConformanceSubject, directory: string): Promise<MarkedDefinition>
```

Writes a skill and two context files under `directory` and answers a definition using them, each part marked.
