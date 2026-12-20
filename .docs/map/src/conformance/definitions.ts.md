# `src/conformance/definitions.ts`

Conformance suite: a session's harness starts with exactly the agent definition it was created from.

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)
- [`src/conformance/sessionImport.ts`](sessionImport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`expectLoadedDefinition`](#interface-expectLoadedDefinition) | function | ×1 | ×1 | Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool. | `src/conformance/definitions.ts:171-176` |
| [`registerDefinitionSuite`](#interface-registerDefinitionSuite) | function | ×1 | ×1 |  | `src/conformance/definitions.ts:62-168` |
| [`writeMarkedDefinition`](#interface-writeMarkedDefinition) | function | ×1 | ×1 | Writes a skill and two context files under `directory` and answers a definition using them, each part marked. | `src/conformance/definitions.ts:179-221` |
| [`MarkedDefinition`](#interface-MarkedDefinition) | type | ×0 | ×0 | A definition whose every part carries a marker the harness must report back. | `src/conformance/definitions.ts:53-60` |

<a id="interface-expectLoadedDefinition"></a>

**`expectLoadedDefinition`** · `src/conformance/definitions.ts:171-176` · function · ×1 files · ×1 uses

```ts
export function expectLoadedDefinition(loaded: LoadedDefinition, definition: MarkedDefinition): void
```

Expects the harness to report every marker and listed tool of `definition`, and not its unlisted tool.

<a id="interface-registerDefinitionSuite"></a>

**`registerDefinitionSuite`** · `src/conformance/definitions.ts:62-168` · function · ×1 files · ×1 uses

```ts
export function registerDefinitionSuite(subject: ConformanceSubject): void
```

<a id="interface-writeMarkedDefinition"></a>

**`writeMarkedDefinition`** · `src/conformance/definitions.ts:179-221` · function · ×1 files · ×1 uses

```ts
export async function writeMarkedDefinition(subject: ConformanceSubject, directory: string): Promise<MarkedDefinition>
```

Writes a skill and two context files under `directory` and answers a definition using them, each part marked.

<a id="interface-MarkedDefinition"></a>

**`MarkedDefinition`** · `src/conformance/definitions.ts:53-60` · type · ×0 files · ×0 uses

```ts
export type MarkedDefinition
```

A definition whose every part carries a marker the harness must report back.
