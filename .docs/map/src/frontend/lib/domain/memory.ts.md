# `src/frontend/lib/domain/memory.ts`

Types of the user memory: topics, the facts stored in them and the edits a person can make

User memory is what agents have stored about the user, as a tree of topics with facts. It is kept by a plugin on the agent host and reaches the browser through a relay in the backend; the memory views and their API client use these names.

Consumes:
- The generated API schema for the answers of `/api/pi/memory/*`

Provides:
- The edit operations the memory views send, a part of those the plugin accepts, and the outcome of each

Invariants:
- Edits are hand-written and must match what the memory plugin accepts: the relay takes them as free JSON

Facts:
- A bad edit is reported in its own result, not as a failed request, so every result must be read
- An update with `expect` fails with `conflict` when the stored text differs from the text last seen
- A fact's `at`, `by` and `why` describe its last change, not its creation

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/memory/MemoryLibrary.tsx`](../../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](../../features/memory/memoryUtils.ts.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](../client/api/memory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TopicNode`](#interface-TopicNode) | type | ×5 | ×15 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:11` |
| [`EditResult`](#interface-EditResult) | type | ×3 | ×3 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:28` |
| [`Topic`](#interface-Topic) | type | ×3 | ×3 | A topic with its facts. | `src/frontend/lib/domain/memory.ts:17` |
| [`TopicEdit`](#interface-TopicEdit) | type | ×3 | ×3 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:20-25` |
| [`TopicFact`](#interface-TopicFact) | type | ×2 | ×4 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:14` |

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:11` · type · ×5 files · ×15 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

<a id="interface-EditResult"></a>

**`EditResult`** · `src/frontend/lib/domain/memory.ts:28` · type · ×3 files · ×3 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

<a id="interface-Topic"></a>

**`Topic`** · `src/frontend/lib/domain/memory.ts:17` · type · ×3 files · ×3 uses

```ts
export type Topic
```

A topic with its facts.

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:20-25` · type · ×3 files · ×3 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:14` · type · ×2 files · ×4 uses

```ts
export type TopicFact
```

A fact of a topic; `at`, `by` and `why` belong to its last change.
