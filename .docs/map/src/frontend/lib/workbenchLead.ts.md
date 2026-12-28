# `src/frontend/lib/workbenchLead.ts`

Writes the opening lines that tell a document chat's agent which file it is about, and when to add them

A document's chat is an ordinary agent thread that does not know its file. The first prompt therefore starts with a lead: lines naming the file, project or canvas. The desktop workbench and the phone's document chat both build it here.

Consumes:
- The opened chat from the backend: which threads the file moved away from, and any PDF text or templates
- Whether the thread holds a user message, which the caller reads from its transcript

Provides:
- The lead lines, and whether a thread is still owed them
- A message text without its lead, so chat titles show the request
- The delivery mode of a send: new turn while idle, else steering the running one or queued after it

Invariants:
- A lead is owed when the thread has no user message or its file moved, never judged by a message count
- A Pi command starting with a slash and a skill call never carry the lead, because the command must stay first
- Every line label a lead can write must also be known to the function that strips leads

Facts:
- File, project and PDF text paths are relative to the thread's working directory when inside it, else absolute; a project's root file is relative to its folder, a canvas is only its file name, the template folder stays absolute
- Stripping removes the lead lines at a message's start, also from stored chats, so it must keep matching what `workbenchLead` and `withLead` write; lines a user typed in that form go too

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](paths.ts.md)
- [`src/frontend/lib/store.ts`](store.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../features/mobile/workbench/DocumentChatSheet.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../features/workbench/NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../features/workbench/WorkbenchChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../hooks/useDocumentChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileLead`](#interface-fileLead) | function | ×4 | ×4 | The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute. | `src/frontend/lib/workbenchLead.ts:23-25` |
| [`owedLeads`](#interface-owedLeads) | constant | ×2 | ×5 |  | `src/frontend/lib/workbenchLead.ts:20` |
| [`projectLead`](#interface-projectLead) | function | ×2 | ×2 | The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else… | `src/frontend/lib/workbenchLead.ts:28-31` |
| [`withLead`](#interface-withLead) | function | ×2 | ×2 | `text` led by `lead` and a blank line, unless there is no lead or `text` calls a command (`/name`) or a skill… | `src/frontend/lib/workbenchLead.ts:67-70` |
| [`canvasLead`](#interface-canvasLead) | function | ×1 | ×1 | The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only. | `src/frontend/lib/workbenchLead.ts:34-36` |
| [`hasFileMoved`](#interface-hasFileMoved) | function | ×1 | ×1 | Whether the file moved away from the shown thread since it was last told the file's path. | `src/frontend/lib/workbenchLead.ts:52-54` |
| [`holdsUserMessage`](#interface-holdsUserMessage) | function | ×1 | ×1 | Whether the transcript `items` hold a user message, so their thread already got the lead naming the file. | `src/frontend/lib/workbenchLead.ts:57-59` |
| [`isLeadOwed`](#interface-isLeadOwed) | function | ×1 | ×1 | Whether the shown thread still has to be told its file: it holds no user message, or the file moved. | `src/frontend/lib/workbenchLead.ts:62-64` |
| [`sendModeOf`](#interface-sendModeOf) | function | ×1 | ×1 | How a send is delivered: a new turn while idle, else steered into the running one or queued after it. | `src/frontend/lib/workbenchLead.ts:73-76` |
| [`withoutFileLead`](#interface-withoutFileLead) | function | ×1 | ×1 | `text` without the `File:`, `Project:`, `Canvas:`, `Text:` or `Templates:` lines a lead put in front of a first… | `src/frontend/lib/workbenchLead.ts:39-41` |
| [`workbenchLead`](#interface-workbenchLead) | function | ×1 | ×1 | The lead of `chat`: the `named` lines naming the file, then a ready PDF text's `Text:` line, then the LaTeX template… | `src/frontend/lib/workbenchLead.ts:44-49` |
| [`OwedLead`](#interface-OwedLead) | interface | ×0 | ×0 | The lead an open document's chat owes its thread, for the thread's other views: the agent's own tab the document is… | `src/frontend/lib/workbenchLead.ts:14-18` |

<a id="interface-fileLead"></a>

**`fileLead`** · `src/frontend/lib/workbenchLead.ts:23-25` · function · ×4 files · ×4 uses

```ts
export function fileLead(path: string, cwd: string): string
```

The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute.

<a id="interface-owedLeads"></a>

**`owedLeads`** · `src/frontend/lib/workbenchLead.ts:20` · constant · ×2 files · ×5 uses

```ts
export const owedLeads
```

<a id="interface-projectLead"></a>

**`projectLead`** · `src/frontend/lib/workbenchLead.ts:28-31` · function · ×2 files · ×2 uses

```ts
export function projectLead(folder: string, root: string | null, cwd: string): string
```

The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else absolute) and its root file relative to the folder.

<a id="interface-withLead"></a>

**`withLead`** · `src/frontend/lib/workbenchLead.ts:67-70` · function · ×2 files · ×2 uses

```ts
export function withLead(text: string, lead: string | undefined): string
```

`text` led by `lead` and a blank line, unless there is no lead or `text` calls a command (`/name`) or a skill (`$name`), which must stay first.

<a id="interface-canvasLead"></a>

**`canvasLead`** · `src/frontend/lib/workbenchLead.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function canvasLead(key: string): string
```

The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only.

<a id="interface-hasFileMoved"></a>

**`hasFileMoved`** · `src/frontend/lib/workbenchLead.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function hasFileMoved(chat: OpenedWorkbenchChat): boolean
```

Whether the file moved away from the shown thread since it was last told the file's path.

<a id="interface-holdsUserMessage"></a>

**`holdsUserMessage`** · `src/frontend/lib/workbenchLead.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function holdsUserMessage(items: ThreadItem[]): boolean
```

Whether the transcript `items` hold a user message, so their thread already got the lead naming the file.

<a id="interface-isLeadOwed"></a>

**`isLeadOwed`** · `src/frontend/lib/workbenchLead.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function isLeadOwed(chat: OpenedWorkbenchChat, hasUserMessage: boolean): boolean
```

Whether the shown thread still has to be told its file: it holds no user message, or the file moved.

<a id="interface-sendModeOf"></a>

**`sendModeOf`** · `src/frontend/lib/workbenchLead.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function sendModeOf(queueMode: "steer" | "followUp", isRunning: boolean): SendMode
```

How a send is delivered: a new turn while idle, else steered into the running one or queued after it.

<a id="interface-withoutFileLead"></a>

**`withoutFileLead`** · `src/frontend/lib/workbenchLead.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function withoutFileLead(text: string): string
```

`text` without the `File:`, `Project:`, `Canvas:`, `Text:` or `Templates:` lines a lead put in front of a first message, so chat titles show the request.

<a id="interface-workbenchLead"></a>

**`workbenchLead`** · `src/frontend/lib/workbenchLead.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function workbenchLead(named: string, chat: OpenedWorkbenchChat): string
```

The lead of `chat`: the `named` lines naming the file, then a ready PDF text's `Text:` line, then the LaTeX template sets' `Templates:` line.

<a id="interface-OwedLead"></a>

**`OwedLead`** · `src/frontend/lib/workbenchLead.ts:14-18` · interface · ×0 files · ×0 uses

```ts
export interface OwedLead
```

The lead an open document's chat owes its thread, for the thread's other views: the agent's own tab the document is snapped in beside.
