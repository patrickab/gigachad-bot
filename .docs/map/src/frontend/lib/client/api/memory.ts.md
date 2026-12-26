# `src/frontend/lib/client/api/memory.ts`

Backend calls that read and edit the memory agents keep about the user.

Consumes:
- The backend's relay to the host's memory plugin, under `/api/pi/memory`

Provides:
- The topic tree, one topic's facts, and edits made as the user

Facts:
- The plugin refuses with a plain `{code, message}` body instead of FastAPI's `detail`: calls must go through `relayedDataOf`, else message and code are lost
- Edits on one topic are all-or-nothing, but a batch over several topics can partly succeed: each result must be read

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
| [`editTopics`](#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:17-20` |
| [`readTopic`](#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:12-14` |
| [`topicTree`](#interface-topicTree) | function | ×1 | ×2 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:7-9` |

<a id="interface-editTopics"></a>

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]>
```

Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order.

<a id="interface-readTopic"></a>

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

<a id="interface-topicTree"></a>

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:7-9` · function · ×1 files · ×2 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.
