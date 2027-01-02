# `src/frontend/features/threads/recordedContent.ts`

What the performance records count of a thread: its messages, the user's newest one and whether the model answered it.…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`selectMessageCount`](#interface-selectMessageCount) | constant | ×3 | ×3 |  | `src/frontend/features/threads/recordedContent.ts:5-6` |
| [`selectHasOutput`](#interface-selectHasOutput) | function | ×2 | ×2 | Whether the model answered anything after the newest question. | `src/frontend/features/threads/recordedContent.ts:21-25` |
| [`selectOwnMessage`](#interface-selectOwnMessage) | constant | ×2 | ×2 | The user's newest message, also one the agent has not read yet. | `src/frontend/features/threads/recordedContent.ts:13` |
| [`selectQuestion`](#interface-selectQuestion) | constant | ×2 | ×2 | The newest message of the user that the agent has read. | `src/frontend/features/threads/recordedContent.ts:9-10` |

<a id="interface-selectMessageCount"></a>

**`selectMessageCount`** · `src/frontend/features/threads/recordedContent.ts:5-6` · constant · ×3 files · ×3 uses

```ts
export const selectMessageCount
```

<a id="interface-selectHasOutput"></a>

**`selectHasOutput`** · `src/frontend/features/threads/recordedContent.ts:21-25` · function · ×2 files · ×2 uses

```ts
export function selectHasOutput({ thread: { transcript: { items, streaming } } }: LiveThreadState): boolean
```

Whether the model answered anything after the newest question.

<a id="interface-selectOwnMessage"></a>

**`selectOwnMessage`** · `src/frontend/features/threads/recordedContent.ts:13` · constant · ×2 files · ×2 uses

```ts
export const selectOwnMessage
```

The user's newest message, also one the agent has not read yet.

<a id="interface-selectQuestion"></a>

**`selectQuestion`** · `src/frontend/features/threads/recordedContent.ts:9-10` · constant · ×2 files · ×2 uses

```ts
export const selectQuestion
```

The newest message of the user that the agent has read.
