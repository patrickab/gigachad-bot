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

- [`src/frontend/features/memory/MemoryLibrary.tsx`](MemoryLibrary.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](snapMemoryView.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](useMemoryLibrary.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`topicTitle`](#interface-topicTitle) | function | ×2 | ×4 | A topic's path as a title, below `parent` without it: "coding_preferences/web_ui" is "Coding preferences / Web ui". | `src/frontend/features/memory/memoryUtils.ts:36-42` |
| [`matchingTopics`](#interface-matchingTopics) | function | ×1 | ×1 | The tree with only the topics whose path or descriptor holds `query`, and those above them. | `src/frontend/features/memory/memoryUtils.ts:25-33` |
| [`newestFirst`](#interface-newestFirst) | function | ×1 | ×2 | Facts newest change first; ties keep their order. | `src/frontend/features/memory/memoryUtils.ts:61-63` |
| [`topicSections`](#interface-topicSections) | function | ×1 | ×1 | The tree as sections: the single topics first, then every topic that has subtopics, with itself and all of them. | `src/frontend/features/memory/memoryUtils.ts:16-22` |
| [`withTopic`](#interface-withTopic) | function | ×1 | ×1 | The tree with a new empty topic at `path`, under its parent when the tree holds it, else at the top level. | `src/frontend/features/memory/memoryUtils.ts:45-58` |
| [`TopicSection`](#interface-TopicSection) | interface | ×0 | ×0 | Topics listed together: under the top-level topic `name`, or "" for those without subtopics. | `src/frontend/features/memory/memoryUtils.ts:5-8` |

<a id="interface-topicTitle"></a>

**`topicTitle`** · `src/frontend/features/memory/memoryUtils.ts:36-42` · function · ×2 files · ×4 uses

```ts
export function topicTitle(path: string, parent = ""): string
```

A topic's path as a title, below `parent` without it: "coding_preferences/web_ui" is "Coding preferences / Web ui".

<a id="interface-matchingTopics"></a>

**`matchingTopics`** · `src/frontend/features/memory/memoryUtils.ts:25-33` · function · ×1 files · ×1 uses

```ts
export function matchingTopics(nodes: readonly TopicNode[], query: string): TopicNode[]
```

The tree with only the topics whose path or descriptor holds `query`, and those above them.

<a id="interface-newestFirst"></a>

**`newestFirst`** · `src/frontend/features/memory/memoryUtils.ts:61-63` · function · ×1 files · ×2 uses

```ts
export function newestFirst(facts: readonly TopicFact[]): TopicFact[]
```

Facts newest change first; ties keep their order.

<a id="interface-topicSections"></a>

**`topicSections`** · `src/frontend/features/memory/memoryUtils.ts:16-22` · function · ×1 files · ×1 uses

```ts
export function topicSections(nodes: readonly TopicNode[]): TopicSection[]
```

The tree as sections: the single topics first, then every topic that has subtopics, with itself and all of them.

<a id="interface-withTopic"></a>

**`withTopic`** · `src/frontend/features/memory/memoryUtils.ts:45-58` · function · ×1 files · ×1 uses

```ts
export function withTopic(nodes: readonly TopicNode[], path: string, descriptor: string): TopicNode[]
```

The tree with a new empty topic at `path`, under its parent when the tree holds it, else at the top level.

<a id="interface-TopicSection"></a>

**`TopicSection`** · `src/frontend/features/memory/memoryUtils.ts:5-8` · interface · ×0 files · ×0 uses

```ts
export interface TopicSection
```

Topics listed together: under the top-level topic `name`, or "" for those without subtopics.
