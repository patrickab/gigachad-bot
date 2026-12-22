# `packages/memory-store/ts/user_memory/edit.ts`

Every write of the user_memory plugin: batched topic edits, all-or-nothing per topic, under one writer lock.

Edits are grouped by topic, checked in call order against the state earlier edits leave, and written as one appendWith batch per topic log; topic moves rename the log and child folder after the batches.

Consumes:
- topics.ts reads, paths and the fact record
- store/paths.ts internals (LOCKS_DIR, isMemoryStore, resolveRoot, shown) and store/write.ts createMemoryStore, by relative path, not through the root entry
- lock.ts withLock

Provides:
- editTopics

Invariants:
- A fact move writes its target before its source, so a crash leaves it in both logs, never neither
- Topic moves are not crash-safe between renaming the log and the child folder

Facts:
- withWriterLock is a copy of the per-process queue in log/records.ts and store/write.ts
- repo_map plugin reaches core only through ts/index.ts; this plugin imports core internals directly

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](../lock.ts.md)
- [`packages/memory-store/ts/log/records.ts`](../log/records.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](../store/paths.ts.md)
- [`packages/memory-store/ts/store/write.ts`](../store/write.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`editTopics`](#interface-editTopics) | function | ×2 | ×2 | Applies `edits` in order, all-or-nothing per topic; one result per edit, in order. Rejects only with `busy` (lock not… | `packages/memory-store/ts/user_memory/edit.ts:81-91` |

<a id="interface-editTopics"></a>

**`editTopics`** · `packages/memory-store/ts/user_memory/edit.ts:81-91` · function · ×2 files · ×2 uses

```ts
export async function editTopics(edits: TopicEdit[], options: UserMemoryOptions & { actor: string }): Promise<EditResult[]>
```

Applies `edits` in order, all-or-nothing per topic; one result per edit, in order.
Rejects only with `busy` (lock not obtained) or `corrupt` (a topic log that does not parse).
