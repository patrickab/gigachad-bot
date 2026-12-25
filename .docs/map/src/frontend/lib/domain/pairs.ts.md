# `src/frontend/lib/domain/pairs.ts`

Groups chat messages into question and answer pairs and gives each pair a key that stays stable across edits

The chat shows and edits a conversation by pairs of a question and its answer. Pairs need keys that survive deleting an earlier pair or streaming a new answer, which their position in the list cannot give.

Consumes:
- A message list that alternates user and assistant

Provides:
- Pairs with both their message index and their position among the pairs
- Keys derived from the previous list's keys

Invariants:
- A pair starts at an even message index: a list that breaks the alternation loses pairs
- Keys match by message object identity: replacing both messages of a pair at once gives it a new key
- Each key computation must receive the previous result, else all keys start over

Facts:
- A question without an answer yet is paired with an empty assistant message that is not in the message list

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../../features/chat/ChatPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pairMessages`](#interface-pairMessages) | function | ×3 | ×4 | Pair user/assistant messages, padding a missing assistant reply with an empty one. | `src/frontend/lib/domain/pairs.ts:14-21` |
| [`Pair`](#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:4-11` |
| [`keyPairs`](#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed… | `src/frontend/lib/domain/pairs.ts:34-47` |
| [`PairKeys`](#interface-PairKeys) | interface | ×0 | ×0 | Stable keys of the pairs of one message list, and what the next list's keys derive from. | `src/frontend/lib/domain/pairs.ts:24-28` |

<a id="interface-pairMessages"></a>

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:14-21` · function · ×3 files · ×4 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

Pair user/assistant messages, padding a missing assistant reply with an empty one.

<a id="interface-Pair"></a>

**`Pair`** · `src/frontend/lib/domain/pairs.ts:4-11` · interface · ×2 files · ×5 uses

```ts
export interface Pair
```

One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index.

<a id="interface-keyPairs"></a>

**`keyPairs`** · `src/frontend/lib/domain/pairs.ts:34-47` · function · ×1 files · ×2 uses

```ts
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys
```

A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed answer,
a toggled attachment): a pair keeps the key of the earlier pair that shares a message with it, else it takes a new one.

<a id="interface-PairKeys"></a>

**`PairKeys`** · `src/frontend/lib/domain/pairs.ts:24-28` · interface · ×0 files · ×0 uses

```ts
export interface PairKeys
```

Stable keys of the pairs of one message list, and what the next list's keys derive from.
