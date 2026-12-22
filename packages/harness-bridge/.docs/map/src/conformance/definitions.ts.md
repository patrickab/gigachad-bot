# `src/conformance/definitions.ts`

Conformance suite: a session's harness starts with exactly the agent definition it was created from.

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)
- [`src/conformance/sessionImport.ts`](sessionImport.ts.md)
- [`src/conformance/setAgent.ts`](setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`expectLoadedDefinition`](#interface-expectLoadedDefinition) | function | ×2 | ×5 | Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool. | `src/conformance/definitions.ts:179-184` |
| [`writeMarkedDefinition`](#interface-writeMarkedDefinition) | function | ×2 | ×2 | Writes a skill and two context files under `directory` and answers a definition using them, each part marked. | `src/conformance/definitions.ts:187-229` |
| [`BUILTIN_TOOLS`](#interface-BUILTIN_TOOLS) | constant | ×1 | ×1 |  | `src/conformance/definitions.ts:34-45` |
| [`EMPTY_AGENT`](#interface-EMPTY_AGENT) | constant | ×1 | ×7 |  | `src/conformance/definitions.ts:33` |
| [`INVALID_AGENT_DIR_ENTRIES`](#interface-INVALID_AGENT_DIR_ENTRIES) | constant | ×1 | ×1 |  | `src/conformance/definitions.ts:46` |
| [`INVALID_AGENT_DIR_FILES_EXTRAS`](#interface-INVALID_AGENT_DIR_FILES_EXTRAS) | constant | ×1 | ×1 | Pi extras fields each holding one invalid `agentDirFiles` key; the last one's key equals its `agentDirEntries` entry. | `src/conformance/definitions.ts:48-51` |
| [`MarkedDefinition`](#interface-MarkedDefinition) | type | ×1 | ×2 | A definition whose every part carries a marker the harness must report back. | `src/conformance/definitions.ts:55-62` |
| [`UNTAKEN_EXTRAS`](#interface-UNTAKEN_EXTRAS) | constant | ×1 | ×1 |  | `src/conformance/definitions.ts:52` |
| [`registerDefinitionSuite`](#interface-registerDefinitionSuite) | function | ×1 | ×1 |  | `src/conformance/definitions.ts:64-161` |
| [`runLoadedDefinitionTurn`](#interface-runLoadedDefinitionTurn) | function | ×1 | ×1 | Runs the subject's `loadedDefinition()` turn on `session` and parses its one assistant message. | `src/conformance/definitions.ts:164-176` |

<a id="interface-expectLoadedDefinition"></a>

**`expectLoadedDefinition`** · `src/conformance/definitions.ts:179-184` · function · ×2 files · ×5 uses

```ts
export function expectLoadedDefinition(loaded: LoadedDefinition, definition: MarkedDefinition): void
```

Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool.

<a id="interface-writeMarkedDefinition"></a>

**`writeMarkedDefinition`** · `src/conformance/definitions.ts:187-229` · function · ×2 files · ×2 uses

```ts
export async function writeMarkedDefinition(subject: ConformanceSubject, directory: string): Promise<MarkedDefinition>
```

Writes a skill and two context files under `directory` and answers a definition using them, each part marked.

<a id="interface-BUILTIN_TOOLS"></a>

**`BUILTIN_TOOLS`** · `src/conformance/definitions.ts:34-45` · constant · ×1 files · ×1 uses

```ts
export const BUILTIN_TOOLS
```

<a id="interface-EMPTY_AGENT"></a>

**`EMPTY_AGENT`** · `src/conformance/definitions.ts:33` · constant · ×1 files · ×7 uses

```ts
export const EMPTY_AGENT: AgentDefinition
```

<a id="interface-INVALID_AGENT_DIR_ENTRIES"></a>

**`INVALID_AGENT_DIR_ENTRIES`** · `src/conformance/definitions.ts:46` · constant · ×1 files · ×1 uses

```ts
export const INVALID_AGENT_DIR_ENTRIES
```

<a id="interface-INVALID_AGENT_DIR_FILES_EXTRAS"></a>

**`INVALID_AGENT_DIR_FILES_EXTRAS`** · `src/conformance/definitions.ts:48-51` · constant · ×1 files · ×1 uses

```ts
export const INVALID_AGENT_DIR_FILES_EXTRAS: { [key: string]: Json }[]
```

Pi extras fields each holding one invalid `agentDirFiles` key; the last one's key equals its `agentDirEntries` entry.

<a id="interface-MarkedDefinition"></a>

**`MarkedDefinition`** · `src/conformance/definitions.ts:55-62` · type · ×1 files · ×2 uses

```ts
export type MarkedDefinition
```

A definition whose every part carries a marker the harness must report back.

<a id="interface-UNTAKEN_EXTRAS"></a>

**`UNTAKEN_EXTRAS`** · `src/conformance/definitions.ts:52` · constant · ×1 files · ×1 uses

```ts
export const UNTAKEN_EXTRAS
```

<a id="interface-registerDefinitionSuite"></a>

**`registerDefinitionSuite`** · `src/conformance/definitions.ts:64-161` · function · ×1 files · ×1 uses

```ts
export function registerDefinitionSuite(subject: ConformanceSubject): void
```

<a id="interface-runLoadedDefinitionTurn"></a>

**`runLoadedDefinitionTurn`** · `src/conformance/definitions.ts:164-176` · function · ×1 files · ×1 uses

```ts
export async function runLoadedDefinitionTurn(
  engine: Engine,
  subject: ConformanceSubject,
  session: SessionId,
): Promise<LoadedDefinition>
```

Runs the subject's `loadedDefinition()` turn on `session` and parses its one assistant message.
