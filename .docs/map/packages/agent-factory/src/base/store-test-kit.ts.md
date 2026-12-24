# `packages/agent-factory/src/base/store-test-kit.ts`

Test helper that fills and reads memory stores directly on disk.

Tests use it to set up a store, the folder of facts and documents the factory keeps for a plan, and to check what the code under test left in it. It works synchronously and without the memory-store library.

Consumes:
- memory-store's on-disk format: a `.memory_store` marker, JSON files for memories and markdown files for documents

Provides:
- Seeded facts with predictable ids, counted from the newest as `f0`
- A reading of a store's active facts with their latest update times, documents and declared directories

Invariants:
- It must follow memory-store's file format by hand; a format change there needs one here

Facts:
- A test sets `MEMORY_STORE_ROOT` to the folder it passes as root, else the code under test looks elsewhere
- Seeding overwrites the named entries and keeps every other file but the marker, which it rewrites with the declared directories alone: a brainstorm mark in it is lost
- Seeded memories have an empty description, so writing back what was read drops the descriptions the code under test stored
- Reading leaves out retired facts, memories without active facts and nested stores

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreSeed`](#interface-StoreSeed) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:10` |
| [`writeStore`](#interface-writeStore) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:27-39` |
| [`readStore`](#interface-readStore) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/store-test-kit.ts:50-69` |

<a id="interface-StoreSeed"></a>

**`StoreSeed`** · `packages/agent-factory/src/base/store-test-kit.ts:10` · type · ×1 files · ×1 uses

```ts
export type StoreSeed
```

<a id="interface-writeStore"></a>

**`writeStore`** · `packages/agent-factory/src/base/store-test-kit.ts:27-39` · function · ×1 files · ×1 uses

```ts
export function writeStore(root: string, store: string, data: StoreSeed): void
```

<a id="interface-readStore"></a>

**`readStore`** · `packages/agent-factory/src/base/store-test-kit.ts:50-69` · function · ×0 files · ×0 uses

```ts
export function readStore(root: string, store: string): StoreSeed
```
