# `src/frontend/features/memory/memoryUtils.ts`

Pure helpers for the Memory window's topic tree and facts: flattening, naming, inserting and sorting.

Consumes:
- Topic paths separated by slashes, where the last segment is the name under the parent

Provides:
- The optimistic tree shown before the backend has confirmed a new topic

Facts:
- A new topic whose parent is not in the tree lands at the top level
- Fact times are compared as strings, so newest-first order relies on one uniform timestamp format

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/lib/domain/memory.ts`](../../lib/domain/memory.ts.md)

## Imported by

- [`src/frontend/features/memory/Overview.tsx`](Overview.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factCountLabel`](#interface-factCountLabel) | function | ×1 | ×1 | "1 fact", "3 facts". | `src/frontend/features/memory/memoryUtils.ts:42-44` |
| [`newestFirst`](#interface-newestFirst) | function | ×1 | ×2 | Facts newest change first; ties keep their order. | `src/frontend/features/memory/memoryUtils.ts:37-39` |
| [`topicName`](#interface-topicName) | function | ×1 | ×1 | A topic's last path segment: its name under its parent. | `src/frontend/features/memory/memoryUtils.ts:16-18` |
| [`topicRows`](#interface-topicRows) | function | ×1 | ×1 | The tree as rows, each topic followed by its subtopics. | `src/frontend/features/memory/memoryUtils.ts:11-13` |
| [`withTopic`](#interface-withTopic) | function | ×1 | ×1 | The tree with a new empty topic at `path`, under its parent when the tree holds it, else at the top level. | `src/frontend/features/memory/memoryUtils.ts:21-34` |
| [`TopicRow`](#interface-TopicRow) | interface | ×0 | ×0 | A topic of the tree as one row of the overview: `depth` 0 for a top-level topic. | `src/frontend/features/memory/memoryUtils.ts:5-8` |

<a id="interface-factCountLabel"></a>

**`factCountLabel`** · `src/frontend/features/memory/memoryUtils.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function factCountLabel(count: number): string
```

"1 fact", "3 facts".

<a id="interface-newestFirst"></a>

**`newestFirst`** · `src/frontend/features/memory/memoryUtils.ts:37-39` · function · ×1 files · ×2 uses

```ts
export function newestFirst(facts: readonly TopicFact[]): TopicFact[]
```

Facts newest change first; ties keep their order.

<a id="interface-topicName"></a>

**`topicName`** · `src/frontend/features/memory/memoryUtils.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function topicName(path: string): string
```

A topic's last path segment: its name under its parent.

<a id="interface-topicRows"></a>

**`topicRows`** · `src/frontend/features/memory/memoryUtils.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function topicRows(nodes: readonly TopicNode[], depth = 0): TopicRow[]
```

The tree as rows, each topic followed by its subtopics.

<a id="interface-withTopic"></a>

**`withTopic`** · `src/frontend/features/memory/memoryUtils.ts:21-34` · function · ×1 files · ×1 uses

```ts
export function withTopic(nodes: readonly TopicNode[], path: string, descriptor: string): TopicNode[]
```

The tree with a new empty topic at `path`, under its parent when the tree holds it, else at the top level.

<a id="interface-TopicRow"></a>

**`TopicRow`** · `src/frontend/features/memory/memoryUtils.ts:5-8` · interface · ×0 files · ×0 uses

```ts
export interface TopicRow
```

A topic of the tree as one row of the overview: `depth` 0 for a top-level topic.
