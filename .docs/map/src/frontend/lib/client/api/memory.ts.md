# `src/frontend/lib/client/api/memory.ts`

The host's user memory through the backend relay `/api/pi/memory/*` (contract user-memory-wiring); typed by the…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../domain/memory.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`editTopics`](#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:35-38` |
| [`readTopic`](#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:30-32` |
| [`topicTree`](#interface-topicTree) | function | ×1 | ×2 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:25-27` |

<a id="interface-editTopics"></a>

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:35-38` · function · ×1 files · ×1 uses

```ts
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]>
```

Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order.

<a id="interface-readTopic"></a>

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

<a id="interface-topicTree"></a>

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:25-27` · function · ×1 files · ×2 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.
