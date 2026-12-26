# `packages/harness-bridge/src/library/library.ts`

`openLibrary` (contract `agent-library`): installs, previews, updates, lists and removes agents, skills and connectors,…

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/agents/layerKinds.ts`](../agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/claudeFormats.ts`](claudeFormats.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](storage.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openLibrary`](#interface-openLibrary) | function | ×1 | ×0 |  | `packages/harness-bridge/src/library/library.ts:54-138` |
| [`LibraryOptions`](#interface-LibraryOptions) | type | ×0 | ×0 | `directory`: by default the machine's library; `formats` (default: Claude's): the first that knows a path reads it. | `packages/harness-bridge/src/library/library.ts:45` |

<a id="interface-openLibrary"></a>

**`openLibrary`** · `packages/harness-bridge/src/library/library.ts:54-138` · function · ×1 files · ×0 uses

```ts
export function openLibrary(options: LibraryOptions = {}): Library
```

<a id="interface-LibraryOptions"></a>

**`LibraryOptions`** · `packages/harness-bridge/src/library/library.ts:45` · type · ×0 files · ×0 uses

```ts
export type LibraryOptions
```

`directory`: by default the machine's library; `formats` (default: Claude's): the first that knows a path reads it.
