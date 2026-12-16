# `src/frontend/lib/domain/histories.ts`

?

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](../../features/navigation/ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/lib/backend/api/chat.ts`](../backend/api/chat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchMeta`](#interface-BranchMeta) | interface | ×4 | ×9 |  | `src/frontend/lib/domain/histories.ts:7-13` |
| [`BranchChild`](#interface-BranchChild) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:15-18` |
| [`ChatHistoriesResponse`](#interface-ChatHistoriesResponse) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/histories.ts:3-5` |
| [`ChatHistory`](#interface-ChatHistory) | interface | ×1 | ×1 | A saved chat as `GET /chat-histories/&lt;file>` returns it. | `src/frontend/lib/domain/histories.ts:21-30` |

<a id="interface-BranchMeta"></a>

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:7-13` · interface · ×4 files · ×9 uses

```ts
export interface BranchMeta
```

<a id="interface-BranchChild"></a>

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:15-18` · interface · ×1 files · ×1 uses

```ts
export interface BranchChild
```

<a id="interface-ChatHistoriesResponse"></a>

**`ChatHistoriesResponse`** · `src/frontend/lib/domain/histories.ts:3-5` · interface · ×1 files · ×2 uses

```ts
export interface ChatHistoriesResponse
```

<a id="interface-ChatHistory"></a>

**`ChatHistory`** · `src/frontend/lib/domain/histories.ts:21-30` · interface · ×1 files · ×1 uses

```ts
export interface ChatHistory
```

A saved chat as `GET /chat-histories/<file>` returns it.
