# `pi-host/src/host/entries.ts`

Pi session-file entry shape, user-prompt test and the parentId branch walk used by pi-host.

Consumes:
- Parsed Pi session entries (no I/O)

Provides:
- Entry type: type, id, parentId plus free fields
- isPrompt: type message with role user
- pathToRoot: root-to-leaf by parentId

Invariants:
- Walk stops on a missing parent or a repeated id

Facts:
- Only message/role are inspected here; other entry types (model_change, session_info, custom, compaction) pass through untyped

## Directory

- [`pi-host/src/host/`](../host.md)

## Imported by

- [`pi-host/src/catalog/entries.ts`](../catalog/entries.ts.md)
- [`pi-host/src/host/local/fork.ts`](local/fork.ts.md)
- [`pi-host/src/host/local/search.ts`](local/search.ts.md)
- [`pi-host/src/host/local/turns.ts`](local/turns.ts.md)
- [`pi-host/src/supervisor/session.ts`](../supervisor/session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pathToRoot`](#interface-pathToRoot) | function | ×5 | ×5 | Root-to-leaf path by `parentId`; a missing parent or a repeated id ends the walk. | `pi-host/src/host/entries.ts:16-26` |
| [`Entry`](#interface-Entry) | type | ×4 | ×13 |  | `pi-host/src/host/entries.ts:8` |
| [`isPrompt`](#interface-isPrompt) | function | ×2 | ×3 | True for a user message entry. | `pi-host/src/host/entries.ts:11-13` |

<a id="interface-pathToRoot"></a>

**`pathToRoot`** · `pi-host/src/host/entries.ts:16-26` · function · ×5 files · ×5 uses

```ts
export function pathToRoot<T extends { id: string; parentId: string | null }>(entries: readonly T[], leafId: string | null): T[]
```

Root-to-leaf path by `parentId`; a missing parent or a repeated id ends the walk.

<a id="interface-Entry"></a>

**`Entry`** · `pi-host/src/host/entries.ts:8` · type · ×4 files · ×13 uses

```ts
export type Entry
```

<a id="interface-isPrompt"></a>

**`isPrompt`** · `pi-host/src/host/entries.ts:11-13` · function · ×2 files · ×3 uses

```ts
export function isPrompt(entry: { type?: unknown; message?: unknown }): boolean
```

True for a user message entry.
