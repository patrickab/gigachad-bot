# `src/frontend/features/mobile`

The phone UI's screens: agent sessions, chats, files, documents, canvases and factory work, built for touch.

The pages under `/m` show these screens, which work on the same backend data, agent threads and chat history as the desktop, so work started on one device continues on the other. From the phone the user begins an agent session, a chat or a factory task (a background coding job), follows and steers agent and factory work, and reviews the changes of a session or task with comments. Text files can be edited in a plain text field, while canvases and architecture diagrams are read-only. Once the backend config refuses a login host access, the screens stop offering it the factory, agent sessions and the list of workbench documents, and keep chats, files and canvases.

The desktop start page offers the phone UI on a phone-sized touch screen (`PhoneOffer.tsx`). Taking the offer is stored, so that the app's bare address then opens the phone UI, until the user follows the sessions screen's link back to the desktop UI.

The layout of the `/m` pages renders `MobileClient.tsx`, which sets up the data layer and performance recording, and each screen sits in the frame of `MobileScreen.tsx`, which loads the user's settings and backend config and leads Back to the phone screen visited before, else one level up. A list links to a page through the addresses in `routes.ts`, which carry ids in the query string because the app is a static export, and the page reads them back for its screen to load the content. Screens that send messages share `MobileComposer.tsx` and decide themselves what sending and stopping mean, while unsent messages live outside the screens in `drafts.ts`, their text also stored on the device and attached files only until the page is dropped. A rejected send puts the message back in front of what was typed since and shows why.

## Boundaries

- Other features are imported only where the frontend's lint rules list it (src/frontend/eslint.config.mjs); what the phone shares with the coding-agent tab lives in `features/threads`, not `features/pi`
- The phone draws architecture diagrams with its own read-only view instead of the desktop's diagram editor
- Screens that make requests need the data layer set up first; under `app/m` the layout does that through `MobileClient.tsx`
- Used by the phone pages under `app/m`, and by the desktop start page for the banner that offers the phone UI

## Where to change

- Add a phone page or a parameter to an existing address: `src/frontend/features/mobile/MobileScreen.tsx`, `src/frontend/features/mobile/routes.ts`
- Change where Back leads from a screen or a file view: `src/frontend/features/mobile/routes.ts`, `src/frontend/features/mobile/screenTrail.ts`
- Change how messages or tool calls look, in agent threads and saved chats alike: `src/frontend/features/mobile/thread`
- Change which screen opens a file, or how a file, PDF or diagram is displayed or edited: `src/frontend/features/mobile/files`
- Change what happens to a draft, its attached files or a rejected send: `src/frontend/features/mobile/MobileComposer.tsx`, `src/frontend/features/mobile/composerFiles.ts`, `src/frontend/features/mobile/drafts.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`canvas/`](mobile/canvas.md)                        | Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom. |
| [`chat/`](mobile/chat.md)                            | Saved chats on the phone: begin one, read the conversation, continue it with text and files, and choose the model. |
| [`factory/`](mobile/factory.md)                      | The phone's screens of the agent factory: a repository's overview, and single waves and tasks with their actions. |
| [`files/`](mobile/files.md)                          | Files on the phone: browse mounted folders and projects, read a file full screen, and edit text files. |
| [`new/`](mobile/new.md)                              | The phone screen that starts a new agent session, chat or factory task with its first message. |
| [`review/`](mobile/review.md)                        | Shows a branch's changes at phone width, for reading and reviewing them file by file and line by line. |
| [`sessions/`](mobile/sessions.md)                    | The phone's start list: agent sessions and chats in one list, newest first, searchable and with actions per row. |
| [`thread/`](mobile/thread.md)                        | One agent session on the phone: its live conversation, worktree changes, factory work and subagents. |
| [`workbench/`](mobile/workbench.md)                  | Workbench documents on the phone: a list by project, and a page per document to read, edit its source and ask its agent. |
| [`MobileClient.tsx`](mobile/MobileClient.tsx.md)     | Sets up the phone UI's data layer and performance recording, and in the installed app its session notifications. |
| [`MobileComposer.tsx`](mobile/MobileComposer.tsx.md) | The phone's message field with attachments, dictation, Send and Stop, shared by every phone screen that sends messages. |
| [`MobileScreen.tsx`](mobile/MobileScreen.tsx.md)     | The frame of the phone's screens: header with back link and title, scrolling body and bottom navigation |
| [`ModelSheet.tsx`](mobile/ModelSheet.tsx.md)         | The phone's model picker: a button showing the current model that opens a searchable sheet of models. |
| [`PhoneOffer.tsx`](mobile/PhoneOffer.tsx.md)         | The user's switch between desktop and phone UI: a banner offering the phone layout and the link back. |
| [`composerFiles.ts`](mobile/composerFiles.ts.md)     | Prepares the files of the phone's message box, shrinking large photos before they are sent to an agent. |
| [`drafts.ts`](mobile/drafts.ts.md)                   | Keeps the unsent message of each phone conversation, with its files, model and the one being sent |
| [`routes.ts`](mobile/routes.ts.md)                   | The addresses of the phone UI's pages and the query parameters they carry. |
| [`screenTrail.ts`](mobile/screenTrail.ts.md)         | Tracks which phone screens were walked through, so Back returns to the previous one. |
| [`ui.tsx`](mobile/ui.tsx.md)                         | The phone screens' shared building blocks: sheets, list rows, choices, buttons, fields, notes and performance marks. |
| [`useFollowBottom.ts`](mobile/useFollowBottom.ts.md) | Keeps a phone conversation scrolled to its newest line while the reader is at the bottom. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](chat.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/editor/canvas/`](editor/canvas.md)
- [`src/frontend/features/editor/diff/`](editor/diff.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/features/workbench/`](workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/`](../app.md)
- [`src/frontend/app/m/`](../app/m.md)
- [`src/frontend/app/m/canvas/`](../app/m/canvas.md)
- [`src/frontend/app/m/canvases/`](../app/m/canvases.md)
- [`src/frontend/app/m/chat/`](../app/m/chat.md)
- [`src/frontend/app/m/document/`](../app/m/document.md)
- [`src/frontend/app/m/factory/`](../app/m/factory.md)
- [`src/frontend/app/m/file/`](../app/m/file.md)
- [`src/frontend/app/m/files/`](../app/m/files.md)
- [`src/frontend/app/m/new/`](../app/m/new.md)
- [`src/frontend/app/m/sessions/`](../app/m/sessions.md)
- [`src/frontend/app/m/task/`](../app/m/task.md)
- [`src/frontend/app/m/thread/`](../app/m/thread.md)
- [`src/frontend/app/m/wave/`](../app/m/wave.md)
- [`src/frontend/app/m/workbench/`](../app/m/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileScreen`](mobile/MobileScreen.tsx.md#interface-MobileScreen) | function | ×9 | ×22 |  | `src/frontend/features/mobile/MobileScreen.tsx:42-86` |
| [`AlertNote`](mobile/ui.tsx.md#interface-AlertNote) | function | ×7 | ×14 | Why a screen has nothing to show: a failed load, or a link that names nothing. | `src/frontend/features/mobile/ui.tsx:241-243` |
| [`SESSIONS_HREF`](mobile/routes.ts.md#interface-SESSIONS_HREF) | constant | ×4 | ×5 |  | `src/frontend/features/mobile/routes.ts:7` |
| [`CANVASES_HREF`](mobile/routes.ts.md#interface-CANVASES_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`FACTORY_HREF`](mobile/routes.ts.md#interface-FACTORY_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:11` |
| [`WORKBENCH_HREF`](mobile/routes.ts.md#interface-WORKBENCH_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`WorkbenchTabs`](mobile/workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:14-26` |
| [`useShownSurface`](mobile/ui.tsx.md#interface-useShownSurface) | function | ×2 | ×2 | Records what a screen shows, `count` being what it lists; `isReady` once that content is painted. | `src/frontend/features/mobile/ui.tsx:26-29` |
| [`ArchitectureFileView`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:28-36` |
| [`ArchitectureFileView`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`BrowserOnly`](mobile/ui.tsx.md#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only: phone screens read device storage and abilities in their first render. | `src/frontend/features/mobile/ui.tsx:49-51` |
| [`CanvasList`](mobile/canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:23-36` |
| [`CanvasLoad`](mobile/canvas/useCanvasDocument.ts.md#interface-CanvasLoad) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:11-17` |
| [`CanvasViewer`](mobile/canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:73-103` |
| [`ChatConversation`](mobile/chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:124-173` |
| [`DiskFileScreen`](mobile/files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:20-41` |
| [`DocumentScreen`](mobile/workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | `listedPath` is a stored key or a disk path. | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-125` |
| [`FactoryHome`](mobile/factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:53-62` |
| [`FilesHome`](mobile/files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:109-127` |
| [`FolderScreen`](mobile/files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:144-152` |
| [`MarkdownFileView`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/MarkdownFileView.tsx:13-23` |
| [`MarkdownFileView`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`MobileClient`](mobile/MobileClient.tsx.md#interface-MobileClient) | function | ×1 | ×2 |  | `src/frontend/features/mobile/MobileClient.tsx:32-36` |
| [`MobileFileKind`](mobile/routes.ts.md#interface-MobileFileKind) | type | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:5` |
| [`NewSession`](mobile/new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:71-104` |
| [`NewSessionKind`](mobile/routes.ts.md#interface-NewSessionKind) | type | ×1 | ×2 |  | `src/frontend/features/mobile/routes.ts:16` |
| [`PdfFileView`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×1 | ×1 | `documentKey` names the document when its `path` changes with its content: page and zoom are kept. | `src/frontend/features/mobile/files/PdfFileView.tsx:10-14` |
| [`PdfFileView`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`PhoneOffer`](mobile/PhoneOffer.tsx.md#interface-PhoneOffer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/PhoneOffer.tsx:24-50` |
| [`ProjectScreen`](mobile/files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:184-210` |
| [`SessionsScreen`](mobile/sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:132-202` |
| [`TaskScreen`](mobile/factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` |
| [`ThreadScreen`](mobile/thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:57-130` |
| [`WaveScreen`](mobile/factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` |
| [`WorkbenchList`](mobile/workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:52-75` |
| [`canvasName`](mobile/canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:18-21` |
| [`fileBackHref`](mobile/routes.ts.md#interface-fileBackHref) | function | ×1 | ×1 | Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page. | `src/frontend/features/mobile/routes.ts:46-51` |
| [`isDiskCanvas`](mobile/canvas/useCanvasDocument.ts.md#interface-isDiskCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` |
| [`useChatSession`](mobile/chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:99-241` |
| [`useDiskCanvas`](mobile/canvas/useCanvasDocument.ts.md#interface-useDiskCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:28-47` |
| [`useFilePainted`](mobile/ui.tsx.md#interface-useFilePainted) | function | ×1 | ×1 |  | `src/frontend/features/mobile/ui.tsx:31-40` |
| [`useStoredCanvas`](mobile/canvas/useCanvasDocument.ts.md#interface-useStoredCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:23-26` |

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:42-86` · function · ×9 files · ×22 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```

**`AlertNote`** · `src/frontend/features/mobile/ui.tsx:241-243` · function · ×7 files · ×14 uses

```tsx
export function AlertNote({ children }: { children: ReactNode })
```

Why a screen has nothing to show: a failed load, or a link that names nothing.

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:7` · constant · ×4 files · ×5 uses

```ts
export const SESSIONS_HREF
```

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×2 files · ×2 uses

```ts
export const CANVASES_HREF
```

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:11` · constant · ×2 files · ×2 uses

```ts
export const FACTORY_HREF
```

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_HREF
```

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:14-26` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`useShownSurface`** · `src/frontend/features/mobile/ui.tsx:26-29` · function · ×2 files · ×2 uses

```tsx
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean })
```

Records what a screen shows, `count` being what it lists; `isReady` once that content is painted.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:28-36` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:49-51` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only: phone screens read device storage and abilities in their first render.

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:23-36` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

**`CanvasLoad`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:11-17` · interface · ×1 files · ×1 uses

```ts
export interface CanvasLoad
```

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:73-103` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument })
```

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:124-173` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:20-41` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:47-125` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

`listedPath` is a stored key or a disk path.

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:53-62` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:109-127` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:144-152` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:13-23` · function · ×1 files · ×1 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`MobileClient`** · `src/frontend/features/mobile/MobileClient.tsx:32-36` · function · ×1 files · ×2 uses

```tsx
export function MobileClient({ children }: { children: ReactNode })
```

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:5` · type · ×1 files · ×3 uses

```ts
export type MobileFileKind
```

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:71-104` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:16` · type · ×1 files · ×2 uses

```ts
export type NewSessionKind
```

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:10-14` · function · ×1 files · ×1 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

`documentKey` names the document when its `path` changes with its content: page and zoom are kept.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView)

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:24-50` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:184-210` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:132-202` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:57-130` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:61-87` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:52-75` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:18-21` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

**`fileBackHref`** · `src/frontend/features/mobile/routes.ts:46-51` · function · ×1 files · ×1 uses

```ts
export function fileBackHref(openedFrom: string | null): string
```

Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page.

**`isDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function isDiskCanvas(canvasKey: string): boolean
```

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:99-241` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```

**`useDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:28-47` · function · ×1 files · ×1 uses

```ts
export function useDiskCanvas(path: string): CanvasLoad
```

**`useFilePainted`** · `src/frontend/features/mobile/ui.tsx:31-40` · function · ×1 files · ×1 uses

```tsx
export function useFilePainted(isPainted: boolean, hasFailed = false)
```

**`useStoredCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:23-26` · function · ×1 files · ×1 uses

```ts
export function useStoredCanvas(canvasKey: string): CanvasLoad
```
