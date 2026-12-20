# `src/frontend/lib/domain/histories.ts`

Saved-chat wire shapes of `/api/chat-histories`: aliases of the backend's generated schema.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)
- [`src/frontend/lib/domain/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](../../features/navigation/ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/lib/client/api/chat.ts`](../client/api/chat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchMeta`](#interface-BranchMeta) | type | ×4 | ×10 | `qa_count` is null when the chat's messages are malformed. | `src/frontend/lib/domain/histories.ts:11` |
| [`BranchChild`](#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:13` |
| [`ChatHistoriesResponse`](#interface-ChatHistoriesResponse) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:8` |
| [`ChatHistory`](#interface-ChatHistory) | type | ×1 | ×2 | A saved chat as `GET /chat-histories/&lt;file>` returns it, with the revision it was read at. | `src/frontend/lib/domain/histories.ts:16` |

<a id="interface-BranchMeta"></a>

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:11` · type · ×4 files · ×10 uses

```ts
export type BranchMeta
```

`qa_count` is null when the chat's messages are malformed.

<a id="interface-BranchChild"></a>

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:13` · type · ×1 files · ×1 uses

```ts
export type BranchChild
```

<a id="interface-ChatHistoriesResponse"></a>

**`ChatHistoriesResponse`** · `src/frontend/lib/domain/histories.ts:8` · type · ×1 files · ×1 uses

```ts
export type ChatHistoriesResponse
```

<a id="interface-ChatHistory"></a>

**`ChatHistory`** · `src/frontend/lib/domain/histories.ts:16` · type · ×1 files · ×2 uses

```ts
export type ChatHistory
```

A saved chat as `GET /chat-histories/<file>` returns it, with the revision it was read at.
