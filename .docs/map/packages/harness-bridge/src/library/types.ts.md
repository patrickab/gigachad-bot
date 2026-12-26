# `packages/harness-bridge/src/library/types.ts`

Public types of contract `agent-library`: what the owner installed (agents, skills, connectors), the operations on it…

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
| [`AgentFormat`](#interface-AgentFormat) | type | ×3 | ×5 | One outside format of an agent. | `packages/harness-bridge/src/library/types.ts:61-71` |
| [`LibraryItem`](#interface-LibraryItem) | type | ×2 | ×2 |  | `packages/harness-bridge/src/library/types.ts:30-47` |
| [`LibraryItemKind`](#interface-LibraryItemKind) | type | ×2 | ×5 |  | `packages/harness-bridge/src/library/types.ts:8` |
| [`LibraryOrigin`](#interface-LibraryOrigin) | type | ×2 | ×5 | Where an item came from. `catalogue` and `entry` together are its identity over versions. | `packages/harness-bridge/src/library/types.ts:11-22` |
| [`InstallContent`](#interface-InstallContent) | type | ×1 | ×2 | `path`: absolute; of an agent file or a bundle folder, or of a folder holding SKILL.md. | `packages/harness-bridge/src/library/types.ts:25-28` |
| [`Library`](#interface-Library) | type | ×1 | ×1 |  | `packages/harness-bridge/src/library/types.ts:49-58` |

<a id="interface-AgentFormat"></a>

**`AgentFormat`** · `packages/harness-bridge/src/library/types.ts:61-71` · type · ×3 files · ×5 uses

```ts
export type AgentFormat
```

One outside format of an agent.

<a id="interface-LibraryItem"></a>

**`LibraryItem`** · `packages/harness-bridge/src/library/types.ts:30-47` · type · ×2 files · ×2 uses

```ts
export type LibraryItem
```

<a id="interface-LibraryItemKind"></a>

**`LibraryItemKind`** · `packages/harness-bridge/src/library/types.ts:8` · type · ×2 files · ×5 uses

```ts
export type LibraryItemKind
```

<a id="interface-LibraryOrigin"></a>

**`LibraryOrigin`** · `packages/harness-bridge/src/library/types.ts:11-22` · type · ×2 files · ×5 uses

```ts
export type LibraryOrigin
```

Where an item came from. `catalogue` and `entry` together are its identity over versions.

<a id="interface-InstallContent"></a>

**`InstallContent`** · `packages/harness-bridge/src/library/types.ts:25-28` · type · ×1 files · ×2 uses

```ts
export type InstallContent
```

`path`: absolute; of an agent file or a bundle folder, or of a folder holding SKILL.md.

<a id="interface-Library"></a>

**`Library`** · `packages/harness-bridge/src/library/types.ts:49-58` · type · ×1 files · ×1 uses

```ts
export type Library
```
