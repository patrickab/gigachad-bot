# `src/frontend/lib/client/api/chat.ts`

Backend calls for the plain chat: streaming a reply, saved histories, branches and search.

Consumes:
- The `/api/chat` event stream, the `/api/chat-histories` routes and stored plot assets

Provides:
- A reply stream that can be aborted and iterated
- Loading, saving, moving, branching, merging, deleting, listing and searching saved chats
- The request body of a chat save, which saving a project's chat tab sends too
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
| [`ChatListing`](#interface-ChatListing) | type | ×5 | ×16 | A chat of the user, project chats included. | `src/frontend/lib/client/api/chat.ts:93` |
| [`loadChatHistory`](#interface-loadChatHistory) | function | ×5 | ×7 |  | `src/frontend/lib/client/api/chat.ts:47-51` |
| [`cascadeDelete`](#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:87-90` |
| [`listAllChats`](#interface-listAllChats) | function | ×2 | ×2 | Every chat of the user, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`searchChats`](#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`ChatSearchHit`](#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its first matches. | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchMatch`](#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`SaveChatOptions`](#interface-SaveChatOptions) | interface | ×1 | ×2 | Omitting a field leaves it unchanged server-side. | `src/frontend/lib/client/api/chat.ts:54-60` |
| [`createBranch`](#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:79-81` |
| [`createChatStream`](#interface-createChatStream) | function | ×1 | ×1 | Stream the model's answer. Tool options are sent only when a tool is offered. | `src/frontend/lib/client/api/chat.ts:12-22` |
| [`fetchBranchMeta`](#interface-fetchBranchMeta) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:43-45` |
| [`fetchChatSkills`](#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:25-27` |
| [`fetchChatTools`](#interface-fetchChatTools) | function | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/api/chat.ts:114-116` |
| [`fetchPlotFigure`](#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:30-32` |
| [`listChatHistories`](#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:39-41` |
| [`mergeBranch`](#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:83-85` |
| [`moveHistoryItem`](#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:75-77` |
| [`saveChatHistory`](#interface-saveChatHistory) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:70-73` |
| [`savedChatBody`](#interface-savedChatBody) | function | ×1 | ×1 | The request body that saves a chat, loose or as a project's tab. | `src/frontend/lib/client/api/chat.ts:63-68` |

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the user, project chats included.

<a id="interface-loadChatHistory"></a>

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:47-51` · function · ×5 files · ×7 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

<a id="interface-cascadeDelete"></a>

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:87-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<Schemas["CascadeDeleted"]>
```

<a id="interface-listAllChats"></a>

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the user, newest first.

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

A chat holding the query, with its first matches.

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

<a id="interface-SaveChatOptions"></a>

**`SaveChatOptions`** · `src/frontend/lib/client/api/chat.ts:54-60` · interface · ×1 files · ×2 uses

```ts
export interface SaveChatOptions
```

Omitting a field leaves it unchanged server-side.

<a id="interface-createBranch"></a>

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:79-81` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<Schemas["CreatedBranch"]>
```

<a id="interface-createChatStream"></a>

**`createChatStream`** · `src/frontend/lib/client/api/chat.ts:12-22` · function · ×1 files · ×1 uses

```ts
export function createChatStream({ tools, tool_options, reasoning_effort, ...fields }: ChatRequest): SSEStreamResult
```

Stream the model's answer. Tool options are sent only when a tool is offered.

<a id="interface-fetchBranchMeta"></a>

**`fetchBranchMeta`** · `src/frontend/lib/client/api/chat.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>>
```

<a id="interface-fetchChatSkills"></a>

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:25-27` · function · ×1 files · ×1 uses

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

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

<a id="interface-listChatHistories"></a>

**`listChatHistories`** · `src/frontend/lib/client/api/chat.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse>
```

<a id="interface-mergeBranch"></a>

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<void>
```

<a id="interface-moveHistoryItem"></a>

**`moveHistoryItem`** · `src/frontend/lib/client/api/chat.ts:75-77` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<Schemas["MovedChat"]>
```

<a id="interface-saveChatHistory"></a>

**`saveChatHistory`** · `src/frontend/lib/client/api/chat.ts:70-73` · function · ×1 files · ×1 uses

```ts
export async function saveChatHistory(filename: string, messages: Message[], options: SaveChatOptions): Promise<Schemas["SavedChat"]>
```

<a id="interface-savedChatBody"></a>

**`savedChatBody`** · `src/frontend/lib/client/api/chat.ts:63-68` · function · ×1 files · ×1 uses

```ts
export function savedChatBody(messages: Message[], options: SaveChatOptions)
```

The request body that saves a chat, loose or as a project's tab.
