# `packages/agent-factory/src/base/store-test-kit.ts`

Test helper that fills and reads memory stores directly on disk and gives a test file a scratch home for them.

Tests use it to set up a store, the folder of facts and documents the factory keeps for a plan, and to check what the code under test left in it. Reading and writing are synchronous and go without the memory-store library.

Consumes:
- memory-store's on-disk format: a `.memory_store` marker, JSON files for memories and markdown files for documents
- The environment restore of `base-test-kit.ts`

Provides:
- Seeded facts with predictable ids, counted from the newest as `f0`
- A reading of a store's facts with their latest update times, documents and declared directories
- A factory home and memory store root of a test file's own, emptied before each test, with the environment restored after the file

Invariants:
- It must follow memory-store's file format by hand; a format change there needs one here

Facts:
- A test that seeds under its own root sets `MEMORY_STORE_ROOT` to that folder, else the code under test looks elsewhere
- Seeding overwrites the named entries and keeps every other file but the marker, which it rewrites with the declared directories alone: a brainstorm mark in it is lost
- Seeded memories have an empty description, so writing back what was read drops the descriptions the code under test stored
- Reading leaves out memories without facts and nested stores

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/base-test-kit.ts`](base-test-kit.ts.md)

## Imported by

- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreSeed`](#interface-StoreSeed) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:14` |
| [`writeStore`](#interface-writeStore) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:52-64` |
| [`readStore`](#interface-readStore) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/store-test-kit.ts:75-92` |
| [`useScratchHome`](#interface-useScratchHome) | function | ×0 | ×0 | Points the factory's home and `MEMORY_STORE_ROOT` below a new temp folder for the calling file and answers the store… | `packages/agent-factory/src/base/store-test-kit.ts:25-40` |

<a id="interface-StoreSeed"></a>

**`StoreSeed`** · `packages/agent-factory/src/base/store-test-kit.ts:14` · type · ×1 files · ×1 uses

```ts
export type StoreSeed
```

<a id="interface-writeStore"></a>

**`writeStore`** · `packages/agent-factory/src/base/store-test-kit.ts:52-64` · function · ×1 files · ×1 uses

```ts
export function writeStore(root: string, store: string, data: StoreSeed): void
```

<a id="interface-readStore"></a>

**`readStore`** · `packages/agent-factory/src/base/store-test-kit.ts:75-92` · function · ×0 files · ×0 uses

```ts
export function readStore(root: string, store: string): StoreSeed
```

<a id="interface-useScratchHome"></a>

**`useScratchHome`** · `packages/agent-factory/src/base/store-test-kit.ts:25-40` · function · ×0 files · ×0 uses

```ts
export function useScratchHome(): string
```

Points the factory's home and `MEMORY_STORE_ROOT` below a new temp folder for the calling file and answers the store root.
Both are emptied before each test; the environment is restored and the folder removed after the file.
