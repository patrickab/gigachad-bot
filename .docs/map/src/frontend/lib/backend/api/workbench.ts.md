# `src/frontend/lib/backend/api/workbench.ts`

Workbench preparation, Pi chat and image routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../domain/latex.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`prepareWorkbench`](#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/backend/api/workbench.ts:13-15` |
| [`OpenedWorkbenchChat`](#interface-OpenedWorkbenchChat) | interface | ×1 | ×3 | An opened workbench chat: its live Pi `document` session, the file's link, its kind, folder and, for a PDF, its text. | `src/frontend/lib/backend/api/workbench.ts:49-55` |
| [`PreparedWorkbench`](#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/backend/api/workbench.ts:8-10` |
| [`createWorkbenchDocument`](#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/backend/api/workbench.ts:22-24` |
| [`fetchWorkbenchChats`](#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and the linked Pi sessions pi-host still has, in link order. | `src/frontend/lib/backend/api/workbench.ts:84-87` |
| [`markWorkbenchChatInformed`](#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Session *sessionId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/backend/api/workbench.ts:90-92` |
| [`openWorkbenchChat`](#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the Pi chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/backend/api/workbench.ts:73-81` |
| [`storeWorkbenchImage`](#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/backend/api/workbench.ts:27-29` |
| [`WorkbenchChatKind`](#interface-WorkbenchChatKind) | type | ×0 | ×0 | What a workbench chat is about, from its path: the system prompt and folder follow it. | `src/frontend/lib/backend/api/workbench.ts:32` |
| [`WorkbenchChatLink`](#interface-WorkbenchChatLink) | interface | ×0 | ×0 | The Pi sessions of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds`… | `src/frontend/lib/backend/api/workbench.ts:39-43` |
| [`WorkbenchPdfText`](#interface-WorkbenchPdfText) | type | ×0 | ×0 | A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: &lt;path>`, G3), or `pending`… | `src/frontend/lib/backend/api/workbench.ts:46` |

<a id="interface-prepareWorkbench"></a>

**`prepareWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:13-15` · function · ×2 files · ×2 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

<a id="interface-OpenedWorkbenchChat"></a>

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:49-55` · interface · ×1 files · ×3 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its live Pi `document` session, the file's link, its kind, folder and, for a PDF, its text.

<a id="interface-PreparedWorkbench"></a>

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:8-10` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

<a id="interface-createWorkbenchDocument"></a>

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/workbench.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

<a id="interface-fetchWorkbenchChats"></a>

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/workbench.ts:84-87` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; sessions: PiSessionInfo[] }>
```

The file's chat link and the linked Pi sessions pi-host still has, in link order.

<a id="interface-markWorkbenchChatInformed"></a>

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/workbench.ts:90-92` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, sessionId: string): Promise<WorkbenchChatLink>
```

Session *sessionId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

<a id="interface-openWorkbenchChat"></a>

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:73-81` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, sessionId, new: fresh = false, model, thinking }: { path: string; sessionId?: string; new?: boolean } & PiSessionOptions): Promise<OpenedWorkbenchChat>
```

Open the Pi chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *sessionId* resumes that session, *new* starts one, otherwise the active session resumes (a new one without)
- *model* and *thinking* apply to a new session only, a resumed one keeps its own

<a id="interface-storeWorkbenchImage"></a>

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/workbench.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

<a id="interface-WorkbenchChatKind"></a>

**`WorkbenchChatKind`** · `src/frontend/lib/backend/api/workbench.ts:32` · type · ×0 files · ×0 uses

```ts
export type WorkbenchChatKind
```

What a workbench chat is about, from its path: the system prompt and folder follow it.

<a id="interface-WorkbenchChatLink"></a>

**`WorkbenchChatLink`** · `src/frontend/lib/backend/api/workbench.ts:39-43` · interface · ×0 files · ×0 uses

```ts
export interface WorkbenchChatLink
```

The Pi sessions of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds` lists every one, first linked first.

- `moved` are sessions the file moved away from (a rename): each is told the new path once, then `markWorkbenchChatInformed`

<a id="interface-WorkbenchPdfText"></a>

**`WorkbenchPdfText`** · `src/frontend/lib/backend/api/workbench.ts:46` · type · ×0 files · ×0 uses

```ts
export type WorkbenchPdfText
```

A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: <path>`, G3), or `pending` while it is extracted.
