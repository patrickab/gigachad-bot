# `src/frontend/lib/backend/api/chat.ts`

Chat stream and chat history routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/sse.ts`](../sse.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../domain/histories.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)
- [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatListing`](#interface-ChatListing) | interface | ×3 | ×10 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/backend/api/chat.ts:71-76` |
| [`createChatStream`](#interface-createChatStream) | function | ×2 | ×2 | Tools and tool options are sent only when at least one tool is offered. | `src/frontend/lib/backend/api/chat.ts:9-28` |
| [`loadChatHistory`](#interface-loadChatHistory) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/chat.ts:38-40` |
| [`ChatSearchHit`](#interface-ChatSearchHit) | interface | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/backend/api/chat.ts:87-89` |
| [`ChatSearchMatch`](#interface-ChatSearchMatch) | interface | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/backend/api/chat.ts:79-84` |
| [`cascadeDelete`](#interface-cascadeDelete) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:66-68` |
| [`createBranch`](#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:58-60` |
| [`fetchBranchMeta`](#interface-fetchBranchMeta) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:34-36` |
| [`listAllChats`](#interface-listAllChats) | function | ×1 | ×1 | Every chat of the login, newest first. | `src/frontend/lib/backend/api/chat.ts:92-95` |
| [`listChatHistories`](#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:30-32` |
| [`mergeBranch`](#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:62-64` |
| [`moveHistoryItem`](#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:54-56` |
| [`saveChatHistory`](#interface-saveChatHistory) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:49-52` |
| [`searchChats`](#interface-searchChats) | function | ×1 | ×1 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/backend/api/chat.ts:98-101` |

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/frontend/lib/backend/api/chat.ts:71-76` · interface · ×3 files · ×10 uses

```ts
export interface ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

<a id="interface-createChatStream"></a>

**`createChatStream`** · `src/frontend/lib/backend/api/chat.ts:9-28` · function · ×2 files · ×2 uses

```ts
export function createChatStream(req: ChatRequest): SSEStreamResult
```

Tools and tool options are sent only when at least one tool is offered.

<a id="interface-loadChatHistory"></a>

**`loadChatHistory`** · `src/frontend/lib/backend/api/chat.ts:38-40` · function · ×2 files · ×2 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

<a id="interface-ChatSearchHit"></a>

**`ChatSearchHit`** · `src/frontend/lib/backend/api/chat.ts:87-89` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchHit extends ChatListing
```

A chat holding the query, with its matches (capped per chat by the backend).

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/chat.ts:79-84` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

<a id="interface-cascadeDelete"></a>

**`cascadeDelete`** · `src/frontend/lib/backend/api/chat.ts:66-68` · function · ×1 files · ×1 uses

```ts
export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }>
```

<a id="interface-createBranch"></a>

**`createBranch`** · `src/frontend/lib/backend/api/chat.ts:58-60` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

<a id="interface-fetchBranchMeta"></a>

**`fetchBranchMeta`** · `src/frontend/lib/backend/api/chat.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>>
```

<a id="interface-listAllChats"></a>

**`listAllChats`** · `src/frontend/lib/backend/api/chat.ts:92-95` · function · ×1 files · ×1 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the login, newest first.

<a id="interface-listChatHistories"></a>

**`listChatHistories`** · `src/frontend/lib/backend/api/chat.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse>
```

<a id="interface-mergeBranch"></a>

**`mergeBranch`** · `src/frontend/lib/backend/api/chat.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<{ status: string }>
```

<a id="interface-moveHistoryItem"></a>

**`moveHistoryItem`** · `src/frontend/lib/backend/api/chat.ts:54-56` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

<a id="interface-saveChatHistory"></a>

**`saveChatHistory`** · `src/frontend/lib/backend/api/chat.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function saveChatHistory(filename: string, messages: Message[] = [], opts: SaveChatHistoryOptions = {}): Promise<{ status: string; filename: string }>
```

<a id="interface-searchChats"></a>

**`searchChats`** · `src/frontend/lib/backend/api/chat.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.
