# `packages/harness-bridge/src/library/types.ts`

Public types of the library of installed agents, skills and connectors, and of the outside agent formats it reads.

Consumes:
- The agent source and connector types, which the library also implements

Provides:
- The library's operations: list, preview without writing, install or update, remove
- The contract of an outside format: `null` when a path is not of it, `invalid_input` when it is but cannot be used
- Where an item came from, the fields of its outside format that have no effect, and the login or agent id it has

Invariants:
- An item's id is stable over updates; catalogue, entry and kind identify it across versions
- Installing the same version again changes nothing
- An origin's version is any non-empty string compared only for equality, never ordered

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/claudeFormats.ts`](claudeFormats.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](library.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](storage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentFormat`](#interface-AgentFormat) | type | ×2 | ×2 |  | `packages/harness-bridge/src/library/types.ts:57-66` |
| [`LibraryItem`](#interface-LibraryItem) | type | ×2 | ×2 |  | `packages/harness-bridge/src/library/types.ts:27-44` |
| [`LibraryItemKind`](#interface-LibraryItemKind) | type | ×2 | ×5 |  | `packages/harness-bridge/src/library/types.ts:5` |
| [`LibraryOrigin`](#interface-LibraryOrigin) | type | ×2 | ×5 | `catalogue` and `entry` together identify an item over its versions. | `packages/harness-bridge/src/library/types.ts:8-19` |
| [`InstallContent`](#interface-InstallContent) | type | ×1 | ×2 | `path`: absolute; an agent file, a bundle folder or a folder holding SKILL.md. | `packages/harness-bridge/src/library/types.ts:22-25` |
| [`Library`](#interface-Library) | type | ×1 | ×1 |  | `packages/harness-bridge/src/library/types.ts:46-55` |

<a id="interface-AgentFormat"></a>

**`AgentFormat`** · `packages/harness-bridge/src/library/types.ts:57-66` · type · ×2 files · ×2 uses

```ts
export type AgentFormat
```

<a id="interface-LibraryItem"></a>

**`LibraryItem`** · `packages/harness-bridge/src/library/types.ts:27-44` · type · ×2 files · ×2 uses

```ts
export type LibraryItem
```

<a id="interface-LibraryItemKind"></a>

**`LibraryItemKind`** · `packages/harness-bridge/src/library/types.ts:5` · type · ×2 files · ×5 uses

```ts
export type LibraryItemKind
```

<a id="interface-LibraryOrigin"></a>

**`LibraryOrigin`** · `packages/harness-bridge/src/library/types.ts:8-19` · type · ×2 files · ×5 uses

```ts
export type LibraryOrigin
```

`catalogue` and `entry` together identify an item over its versions.

<a id="interface-InstallContent"></a>

**`InstallContent`** · `packages/harness-bridge/src/library/types.ts:22-25` · type · ×1 files · ×2 uses

```ts
export type InstallContent
```

`path`: absolute; an agent file, a bundle folder or a folder holding SKILL.md.

<a id="interface-Library"></a>

**`Library`** · `packages/harness-bridge/src/library/types.ts:46-55` · type · ×1 files · ×1 uses

```ts
export type Library
```
