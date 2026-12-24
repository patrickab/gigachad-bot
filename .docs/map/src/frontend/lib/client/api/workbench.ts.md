# `src/frontend/lib/client/api/workbench.ts`

Backend calls that prepare a file for the workbench editor and open the agent chat attached to it.

The workbench shows a document beside an agent chat about it. Each file remembers its chats, so reopening the file resumes the active one, or starts a new one when that thread is gone.

Consumes:
- Backend routes under `/api/workbench`
- A thread's items and imported history, to tell whether the user already wrote in it

Provides:
- A file's absolute disk path, ready to edit; a stored canvas answers its key instead
- The opened chat with its thread, folder, kind and the file's list of chats

Invariants:
- A thread in the link's `moved` list has to be told the file's new path once and then marked as informed

Facts:
- Preparing a stored document moves it to disk, except a PDF, whose library copy is answered, and a canvas, which stays stored; callers must continue with the returned path
- A model applies only to a new thread, a resumed one keeps its own
- Opening a chat reads the whole transcript, because the lead naming the file is sent only to a thread without a user message
- A PDF's text can still be pending when its chat opens
- The wire keeps the word session for what are thread ids

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/api/threads.ts`](threads.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../domain/latex.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`prepareWorkbench`](#interface-prepareWorkbench) | function | ×3 | ×3 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:17-19` |
| [`OpenedWorkbenchChat`](#interface-OpenedWorkbenchChat) | interface | ×2 | ×6 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:56-65` |
| [`PreparedWorkbench`](#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/client/api/workbench.ts:12-14` |
| [`createWorkbenchDocument`](#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:26-29` |
| [`fetchWorkbenchChats`](#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:101-104` |
| [`markWorkbenchChatInformed`](#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:107-110` |
| [`openWorkbenchChat`](#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:79-89` |
| [`storeWorkbenchImage`](#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:32-36` |
| [`WorkbenchChatKind`](#interface-WorkbenchChatKind) | type | ×0 | ×0 | What a workbench chat is about, from its path: the system prompt and folder follow it. | `src/frontend/lib/client/api/workbench.ts:39` |
| [`WorkbenchChatLink`](#interface-WorkbenchChatLink) | interface | ×0 | ×0 | The threads of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds` lists… | `src/frontend/lib/client/api/workbench.ts:46-50` |
| [`WorkbenchPdfText`](#interface-WorkbenchPdfText) | type | ×0 | ×0 | A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: &lt;path>`, G3), `pending` while… | `src/frontend/lib/client/api/workbench.ts:53` |

<a id="interface-prepareWorkbench"></a>

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:17-19` · function · ×3 files · ×3 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

<a id="interface-OpenedWorkbenchChat"></a>

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:56-65` · interface · ×2 files · ×6 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

<a id="interface-PreparedWorkbench"></a>

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:12-14` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

<a id="interface-createWorkbenchDocument"></a>

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

<a id="interface-fetchWorkbenchChats"></a>

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:101-104` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

<a id="interface-markWorkbenchChatInformed"></a>

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:107-110` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

<a id="interface-openWorkbenchChat"></a>

**`openWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:79-89` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

<a id="interface-storeWorkbenchImage"></a>

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:32-36` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

<a id="interface-WorkbenchChatKind"></a>

**`WorkbenchChatKind`** · `src/frontend/lib/client/api/workbench.ts:39` · type · ×0 files · ×0 uses

```ts
export type WorkbenchChatKind
```

What a workbench chat is about, from its path: the system prompt and folder follow it.

<a id="interface-WorkbenchChatLink"></a>

**`WorkbenchChatLink`** · `src/frontend/lib/client/api/workbench.ts:46-50` · interface · ×0 files · ×0 uses

```ts
export interface WorkbenchChatLink
```

The threads of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds` lists every one, first linked first.

- `moved` are threads the file moved away from (a rename): each is told the new path once, then `markWorkbenchChatInformed`

<a id="interface-WorkbenchPdfText"></a>

**`WorkbenchPdfText`** · `src/frontend/lib/client/api/workbench.ts:53` · type · ×0 files · ×0 uses

```ts
export type WorkbenchPdfText
```

A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: <path>`, G3), `pending` while it is extracted, or `failed` when it could not be.
