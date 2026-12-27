# `packages/harness-bridge/src/library/storage.ts`

The library's files on disk: the index of everything ever installed and the copied content.

Consumes:
- The library folder
- `bun:sqlite`, used only as a lock between processes

Provides:
- Lock-free reads of the index and changes that run alone among all processes and leave nothing behind when they fail

Invariants:
- `index.json` is the only truth about what is installed: synced and replaced by rename, so a reader needs no lock and a power failure leaves an old or new file
- Content the index names is never changed, moved or deleted: threads fixed to a version read it by its path
- A missing index is an empty library; one that cannot be read or parsed is `unavailable`, never empty

Facts:
- Links are copied as what they point to: an absolute link would lead back to the caller's download
- The lock is an SQLite exclusive transaction, so the operating system frees it when its holder dies; `bun:sqlite` is imported late because the package entry must load without Bun

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/library/library.ts`](library.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HeldConnector`](#interface-HeldConnector) | type | ×1 | ×3 | As `HeldSkill`; the name it got here is the connector's. | `packages/harness-bridge/src/library/storage.ts:28` |
| [`HeldSkill`](#interface-HeldSkill) | type | ×1 | ×3 | `sourceName`: its name in the installed content, `name` the one it got here. `version`: what a `LayerRef` gives. | `packages/harness-bridge/src/library/storage.ts:25` |
| [`InstalledItem`](#interface-InstalledItem) | type | ×1 | ×8 |  | `packages/harness-bridge/src/library/storage.ts:42-51` |
| [`InstalledVersion`](#interface-InstalledVersion) | type | ×1 | ×6 | What one install recorded: a skill or connector item holds exactly itself, an agent what its bundle brought. | `packages/harness-bridge/src/library/storage.ts:31-40` |
| [`LibraryIndex`](#interface-LibraryIndex) | type | ×1 | ×7 | `items`: in the order of their latest install. | `packages/harness-bridge/src/library/storage.ts:54` |
| [`libraryStorage`](#interface-libraryStorage) | function | ×1 | ×1 |  | `packages/harness-bridge/src/library/storage.ts:71-107` |
| [`CopyContent`](#interface-CopyContent) | type | ×0 | ×0 | Copies a file or folder into the library and answers its lasting path. | `packages/harness-bridge/src/library/storage.ts:57` |
| [`IndexChange`](#interface-IndexChange) | type | ×0 | ×0 | Answers the index to record (the given one: nothing changed) and the result of the whole change. | `packages/harness-bridge/src/library/storage.ts:60-63` |
| [`LibraryStorage`](#interface-LibraryStorage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/library/storage.ts:65-69` |

<a id="interface-HeldConnector"></a>

**`HeldConnector`** · `packages/harness-bridge/src/library/storage.ts:28` · type · ×1 files · ×3 uses

```ts
export type HeldConnector
```

As `HeldSkill`; the name it got here is the connector's.

<a id="interface-HeldSkill"></a>

**`HeldSkill`** · `packages/harness-bridge/src/library/storage.ts:25` · type · ×1 files · ×3 uses

```ts
export type HeldSkill
```

`sourceName`: its name in the installed content, `name` the one it got here. `version`: what a `LayerRef` gives.

<a id="interface-InstalledItem"></a>

**`InstalledItem`** · `packages/harness-bridge/src/library/storage.ts:42-51` · type · ×1 files · ×8 uses

```ts
export type InstalledItem
```

<a id="interface-InstalledVersion"></a>

**`InstalledVersion`** · `packages/harness-bridge/src/library/storage.ts:31-40` · type · ×1 files · ×6 uses

```ts
export type InstalledVersion
```

What one install recorded: a skill or connector item holds exactly itself, an agent what its bundle brought.

<a id="interface-LibraryIndex"></a>

**`LibraryIndex`** · `packages/harness-bridge/src/library/storage.ts:54` · type · ×1 files · ×7 uses

```ts
export type LibraryIndex
```

`items`: in the order of their latest install.

<a id="interface-libraryStorage"></a>

**`libraryStorage`** · `packages/harness-bridge/src/library/storage.ts:71-107` · function · ×1 files · ×1 uses

```ts
export function libraryStorage(directory: string): LibraryStorage
```

<a id="interface-CopyContent"></a>

**`CopyContent`** · `packages/harness-bridge/src/library/storage.ts:57` · type · ×0 files · ×0 uses

```ts
export type CopyContent
```

Copies a file or folder into the library and answers its lasting path.

<a id="interface-IndexChange"></a>

**`IndexChange`** · `packages/harness-bridge/src/library/storage.ts:60-63` · type · ×0 files · ×0 uses

```ts
export type IndexChange<Result>
```

Answers the index to record (the given one: nothing changed) and the result of the whole change.

<a id="interface-LibraryStorage"></a>

**`LibraryStorage`** · `packages/harness-bridge/src/library/storage.ts:65-69` · type · ×0 files · ×0 uses

```ts
export type LibraryStorage
```
