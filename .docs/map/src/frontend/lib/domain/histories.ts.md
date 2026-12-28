# `src/frontend/lib/domain/histories.ts`

Types of saved chats and their branches as the chat history API returns them

Consumes:
- The generated API schema for `/api/chat-histories`, whose messages and usage are loose dictionaries

Provides:
- A saved chat with its messages and usage typed as the frontend uses them, and the revision it was read at

Facts:
- The message and usage types are asserted, not checked: the schema does not guarantee them
- A branch's metadata is empty for a chat that cannot be read, so every field of it is optional
- A branch's `qa_count` is null when the chat's messages are malformed

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](../../features/navigation/ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/lib/client/api/chat.ts`](../client/api/chat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchMeta`](#interface-BranchMeta) | type | ×4 | ×8 | Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed. | `src/frontend/lib/domain/histories.ts:10` |
| [`BranchChild`](#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:12` |
| [`ChatHistoriesResponse`](#interface-ChatHistoriesResponse) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:7` |
| [`ChatHistory`](#interface-ChatHistory) | type | ×1 | ×2 | A saved chat as `GET /chat-histories/&lt;file>` returns it, with the revision it was read at. | `src/frontend/lib/domain/histories.ts:15` |

<a id="interface-BranchMeta"></a>

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:10` · type · ×4 files · ×8 uses

```ts
export type BranchMeta
```

Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed.

<a id="interface-BranchChild"></a>

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:12` · type · ×1 files · ×1 uses

```ts
export type BranchChild
```

<a id="interface-ChatHistoriesResponse"></a>

**`ChatHistoriesResponse`** · `src/frontend/lib/domain/histories.ts:7` · type · ×1 files · ×1 uses

```ts
export type ChatHistoriesResponse
```

<a id="interface-ChatHistory"></a>

**`ChatHistory`** · `src/frontend/lib/domain/histories.ts:15` · type · ×1 files · ×2 uses

```ts
export type ChatHistory
```

A saved chat as `GET /chat-histories/<file>` returns it, with the revision it was read at.
