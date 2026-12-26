# `src/frontend/lib/client/api/workbench.ts`

Backend calls that prepare a file for the workbench editor and open the agent chat attached to it.

The workbench shows a document beside an agent chat about it. Each file remembers its chats, so reopening the file resumes the active one, or starts a new one without one.

Consumes:
- Backend routes under `/api/workbench`

Provides:
- A file's absolute disk path, ready to edit; a stored canvas answers its key instead
- The opened chat with its thread, folder, kind and the file's list of chats

Invariants:
- A thread in the link's `moved` list has to be told the file's new path once and then marked as informed

Facts:
- Preparing a stored document moves it to disk, except a PDF, whose library copy is answered, and a canvas, which stays stored; callers must continue with the returned path
- A model applies only to a new thread, a resumed one keeps its own
- Opening a chat reads no transcript; the caller takes it from the live thread
- A PDF's text can still be pending when its chat opens
- The wire keeps the word session for what are thread ids

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../domain/latex.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`prepareWorkbench`](#interface-prepareWorkbench) | function | ×3 | ×3 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:16-18` |
| [`OpenedWorkbenchChat`](#interface-OpenedWorkbenchChat) | interface | ×2 | ×9 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:65-72` |
| [`PreparedWorkbench`](#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/client/api/workbench.ts:11-13` |
| [`createWorkbenchDocument`](#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:25-28` |
| [`fetchWorkbenchChats`](#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:98-101` |
| [`markWorkbenchChatInformed`](#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:104-107` |
| [`openWorkbenchChat`](#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:86-95` |
| [`storeWorkbenchDiagram`](#interface-storeWorkbenchDiagram) | function | ×1 | ×1 | Store a diagram's drawing (`drawDiagramForPrint`) as PDF next to the LaTeX file at *path*, its file named after *name*. | `src/frontend/lib/client/api/workbench.ts:43-45` |
| [`storeWorkbenchImage`](#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:31-35` |
| [`storeWorkbenchPlot`](#interface-storeWorkbenchPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. | `src/frontend/lib/client/api/workbench.ts:38-40` |
| [`WorkbenchChatKind`](#interface-WorkbenchChatKind) | type | ×0 | ×0 | What a workbench chat is about, from its path: the system prompt and folder follow it. | `src/frontend/lib/client/api/workbench.ts:48` |
| [`WorkbenchChatLink`](#interface-WorkbenchChatLink) | interface | ×0 | ×0 | The threads of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds` lists… | `src/frontend/lib/client/api/workbench.ts:55-59` |
| [`WorkbenchPdfText`](#interface-WorkbenchPdfText) | type | ×0 | ×0 | A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: &lt;path>`, G3), `pending` while… | `src/frontend/lib/client/api/workbench.ts:62` |

<a id="interface-prepareWorkbench"></a>

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:16-18` · function · ×3 files · ×3 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

<a id="interface-OpenedWorkbenchChat"></a>

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:65-72` · interface · ×2 files · ×9 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

<a id="interface-PreparedWorkbench"></a>

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:11-13` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

<a id="interface-createWorkbenchDocument"></a>

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:25-28` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

<a id="interface-fetchWorkbenchChats"></a>

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

<a id="interface-markWorkbenchChatInformed"></a>

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:104-107` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

<a id="interface-openWorkbenchChat"></a>

**`openWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:86-95` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

<a id="interface-storeWorkbenchDiagram"></a>

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/api/workbench.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage>
```

Store a diagram's drawing (`drawDiagramForPrint`) as PDF next to the LaTeX file at *path*, its file named after *name*.

<a id="interface-storeWorkbenchImage"></a>

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

<a id="interface-storeWorkbenchPlot"></a>

**`storeWorkbenchPlot`** · `src/frontend/lib/client/api/workbench.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown.

<a id="interface-WorkbenchChatKind"></a>

**`WorkbenchChatKind`** · `src/frontend/lib/client/api/workbench.ts:48` · type · ×0 files · ×0 uses

```ts
export type WorkbenchChatKind
```

What a workbench chat is about, from its path: the system prompt and folder follow it.

<a id="interface-WorkbenchChatLink"></a>

**`WorkbenchChatLink`** · `src/frontend/lib/client/api/workbench.ts:55-59` · interface · ×0 files · ×0 uses

```ts
export interface WorkbenchChatLink
```

The threads of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds` lists every one, first linked first.

- `moved` are threads the file moved away from (a rename): each is told the new path once, then `markWorkbenchChatInformed`

<a id="interface-WorkbenchPdfText"></a>

**`WorkbenchPdfText`** · `src/frontend/lib/client/api/workbench.ts:62` · type · ×0 files · ×0 uses

```ts
export type WorkbenchPdfText
```

A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: <path>`, G3), `pending` while it is extracted, or `failed` when it could not be.
