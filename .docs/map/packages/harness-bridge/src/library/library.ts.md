# `packages/harness-bridge/src/library/library.ts`

Installs, updates, lists and removes the owner's agents, skills and connectors, and is a source of all three.

Consumes:
- The library storage, the outside agent formats, and the checks of agents and connectors

Provides:
- Installed items as agents, skills and connectors, by name or by a fixed version

Invariants:
- Every install records a new version; superseded and removed ones stay, so a ref that names one keeps working
- An installed agent names what its bundle brought by the name it got here and with `version`
- A new agent id is one no item ever had, removed ones included
- A preview reads the content where it lies and writes nothing

Facts:
- A taken name gets a number; connectors of one name and connection are one: a newcomer takes the existing definition, an update brings its own and the latest install is listed
- An update keeps the item's name and, while nobody else has them, the names of what the bundle brought: a connector's login hangs on its name
- An installed connector keeps its name even when its connection changes while a bundle still holds the old one under it
- The same origin version installed again changes nothing; a removed item installed again is the same item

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
| [`openLibrary`](#interface-openLibrary) | function | ×1 | ×0 |  | `packages/harness-bridge/src/library/library.ts:39-123` |
| [`LibraryOptions`](#interface-LibraryOptions) | type | ×0 | ×0 | `directory`: by default the machine's library. `formats`: by default Claude's; the first that knows a path reads it. | `packages/harness-bridge/src/library/library.ts:30` |

<a id="interface-openLibrary"></a>

**`openLibrary`** · `packages/harness-bridge/src/library/library.ts:39-123` · function · ×1 files · ×0 uses

```ts
export function openLibrary(options: LibraryOptions = {}): Library
```

<a id="interface-LibraryOptions"></a>

**`LibraryOptions`** · `packages/harness-bridge/src/library/library.ts:30` · type · ×0 files · ×0 uses

```ts
export type LibraryOptions
```

`directory`: by default the machine's library. `formats`: by default Claude's; the first that knows a path reads it.
