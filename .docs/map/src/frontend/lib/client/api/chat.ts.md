# `src/frontend/lib/client/api/chat.ts`

Backend calls for the plain chat: streaming a reply, saved histories, branches and search.

Consumes:
- The `/api/chat` event stream, the `/api/chat-histories` routes and stored plot assets

Provides:
- A reply stream that can be aborted and iterated
- Loading, saving, moving, branching, merging, deleting, listing and searching saved chats
- The figure of a stored plot

Invariants:
- History filenames hold folders, so their slashes must stay path separators

Facts:
- A save without an expected revision overwrites
- An unreadable chat's branch metadata is an empty object
- Tool options are sent only when at least one tool is offered
- Saved messages and usage are loose in the schema and only cast to the domain types

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/http/sse.ts`](../http/sse.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../domain/histories.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](projects.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatListing`](#interface-ChatListing) | type | ×5 | ×16 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/client/api/chat.ts:93` |
| [`loadChatHistory`](#interface-loadChatHistory) | function | ×4 | ×6 |  | `src/frontend/lib/client/api/chat.ts:51-55` |
| [`cascadeDelete`](#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:86-90` |
| [`listAllChats`](#interface-listAllChats) | function | ×2 | ×2 | Every chat of the login, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`searchChats`](#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`ChatSearchHit`](#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchMatch`](#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`createBranch`](#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:78-80` |
| [`createChatStream`](#interface-createChatStream) | function | ×1 | ×1 | Every field goes out as it is, so a new one needs no change here. Tool options are sent only when a tool is offered. | `src/frontend/lib/client/api/chat.ts:14-24` |
| [`fetchBranchMeta`](#interface-fetchBranchMeta) | function | ×1 | ×1 | An unreadable chat's entry is `{}`: callers read every field optionally. | `src/frontend/lib/client/api/chat.ts:46-49` |
| [`fetchChatSkills`](#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:27-29` |
| [`fetchChatTools`](#interface-fetchChatTools) | function | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/api/chat.ts:114-116` |
| [`fetchPlotFigure`](#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:32-34` |
| [`listChatHistories`](#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:41-43` |
| [`mergeBranch`](#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:82-84` |
| [`moveHistoryItem`](#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:74-76` |
| [`saveChatHistory`](#interface-saveChatHistory) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:66-72` |

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

<a id="interface-loadChatHistory"></a>

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:51-55` · function · ×4 files · ×6 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

<a id="interface-cascadeDelete"></a>

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:86-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }>
```

<a id="interface-listAllChats"></a>

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the login, newest first.

<a id="interface-searchChats"></a>

**`searchChats`** · `src/frontend/lib/client/api/chat.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

<a id="interface-ChatSearchHit"></a>

**`ChatSearchHit`** · `src/frontend/lib/client/api/chat.ts:99` · type · ×1 files · ×1 uses

```ts
export type ChatSearchHit
```

A chat holding the query, with its matches (capped per chat by the backend).

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

<a id="interface-createBranch"></a>

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:78-80` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

<a id="interface-createChatStream"></a>

**`createChatStream`** · `src/frontend/lib/client/api/chat.ts:14-24` · function · ×1 files · ×1 uses

```ts
export function createChatStream({ tools, tool_options, reasoning_effort, ...fields }: ChatRequest): SSEStreamResult
```

Every field goes out as it is, so a new one needs no change here. Tool options are sent only when a tool is offered.

<a id="interface-fetchBranchMeta"></a>

**`fetchBranchMeta`** · `src/frontend/lib/client/api/chat.ts:46-49` · function · ×1 files · ×1 uses

```ts
export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>>
```

An unreadable chat's entry is `{}`: callers read every field optionally.

<a id="interface-fetchChatSkills"></a>

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function fetchChatSkills(): Promise<Schemas["ChatSkillEntry"][]>
```

The skills a plain chat calls by opening a message with `$<name>`.

<a id="interface-fetchChatTools"></a>

**`fetchChatTools`** · `src/frontend/lib/client/api/chat.ts:114-116` · function · ×1 files · ×1 uses

```ts
export async function fetchChatTools(signal?: AbortSignal): Promise<string[]>
```

The names of the tools a chat may enable.

<a id="interface-fetchPlotFigure"></a>

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

<a id="interface-listChatHistories"></a>

**`listChatHistories`** · `src/frontend/lib/client/api/chat.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse>
```

<a id="interface-mergeBranch"></a>

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:82-84` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<{ status: string }>
```

<a id="interface-moveHistoryItem"></a>

**`moveHistoryItem`** · `src/frontend/lib/client/api/chat.ts:74-76` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

<a id="interface-saveChatHistory"></a>

**`saveChatHistory`** · `src/frontend/lib/client/api/chat.ts:66-72` · function · ×1 files · ×1 uses

```ts
export async function saveChatHistory(filename: string, messages: Message[] = [], opts: SaveChatHistoryOptions = {}): Promise<Schemas["SavedChat"]>
```
