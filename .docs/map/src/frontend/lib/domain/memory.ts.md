# `src/frontend/lib/domain/memory.ts`

Shapes of the host's user memory (memory-store's user_memory plugin, contract user-memory-plugin), served through the…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryPage.tsx`](../../features/memory/MemoryPage.tsx.md)
- [`src/frontend/features/memory/Overview.tsx`](../../features/memory/Overview.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](../../features/memory/memoryUtils.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](../client/api/memory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TopicNode`](#interface-TopicNode) | type | ×4 | ×10 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:11` |
| [`TopicFact`](#interface-TopicFact) | type | ×3 | ×5 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:14` |
| [`EditResult`](#interface-EditResult) | type | ×2 | ×2 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:28` |
| [`Topic`](#interface-Topic) | type | ×2 | ×2 | A topic with its facts. | `src/frontend/lib/domain/memory.ts:17` |
| [`TopicEdit`](#interface-TopicEdit) | type | ×2 | ×2 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:20-25` |

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:11` · type · ×4 files · ×10 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:14` · type · ×3 files · ×5 uses

```ts
export type TopicFact
```

A fact of a topic; `at`, `by` and `why` belong to its last change.

<a id="interface-EditResult"></a>

**`EditResult`** · `src/frontend/lib/domain/memory.ts:28` · type · ×2 files · ×2 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

<a id="interface-Topic"></a>

**`Topic`** · `src/frontend/lib/domain/memory.ts:17` · type · ×2 files · ×2 uses

```ts
export type Topic
```

A topic with its facts.

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:20-25` · type · ×2 files · ×2 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.
