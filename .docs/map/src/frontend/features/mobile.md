# `src/frontend/features/mobile`

The phone UI's screens: agent sessions, chats, files, documents, canvases and factory work, built for touch.

The pages under `/m` show these screens. They use the same backend data, thread state and chat history as the desktop, so work started on one device continues on the other. From the phone the user begins an agent session, a chat or a factory task (a background coding job), follows and steers it, and reviews its changes with comments. Text files can be edited in a plain text field; canvases and architecture diagrams are read-only.

The shared frame in `MobileScreen.tsx` sets up the data layer for the phone as its module loads, loads the user's settings (such as the default model and theme) with the first screen of an app start, and offers the navigation between the root lists; Back returns to the phone screen before this one, which `screenTrail.ts` tracks. A list links to a page through the addresses in `routes.ts`, which carry the id in the query string because the app is a static export; the page reads the id back, and a hook or view from here loads the content. Agent threads, saved chats, new sessions and factory work share the message field in `MobileComposer.tsx`, while each screen decides what sending and stopping mean. Its drafts live in `drafts.ts` outside the screens, one per conversation: the text is also kept on the device, attached files only until the page is dropped. The field empties when a send starts, and a rejected send puts the message back in front of what was typed since, with the reason.

## Boundaries

- The desktop's diagram editor may not be imported here; the phone draws diagrams with its own read-only view
- A phone page that makes requests must render the shared frame, or they run before the data layer is configured; the `/m` entry page only redirects and does without
- Used by the phone pages under `app/m`, and by the desktop start page for the banner that offers the phone UI
- Factory, review and thread logic is the desktop's, shared from its features; only the screens are the phone's own

## Where to change

- Add a phone page or a parameter to an existing address: `src/frontend/features/mobile/MobileScreen.tsx`, `src/frontend/features/mobile/routes.ts`
- Change how messages or tool calls look on the phone, in agent threads and saved chats alike: `src/frontend/features/mobile/thread`
- Change how a file is displayed or edited: `src/frontend/features/mobile/files`
- Change what happens to a draft or its attached files: `src/frontend/features/mobile/composerFiles.ts`, `src/frontend/features/mobile/drafts.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`canvas/`](mobile/canvas.md)                        | Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom. |
| [`chat/`](mobile/chat.md)                            | Saved chats on the phone: begin one, read the conversation, continue it with text and files, and choose the model. |
| [`factory/`](mobile/factory.md)                      | ? |
| [`files/`](mobile/files.md)                          | Files on the phone: browse mounted folders and projects, read a file full screen, and edit text files. |
| [`new/`](mobile/new.md)                              | ? |
| [`review/`](mobile/review.md)                        | ? |
| [`sessions/`](mobile/sessions.md)                    | The phone's start list: agent sessions and chats in one list, newest first, searchable and with actions per row. |
| [`thread/`](mobile/thread.md)                        | One agent session on the phone: its live conversation, the changes of its worktree and the factory work it supervises. |
| [`workbench/`](mobile/workbench.md)                  | Workbench documents on the phone: a list by project, and a page per document to read, edit its source and ask its agent. |
| [`MobileComposer.tsx`](mobile/MobileComposer.tsx.md) | The phone's message field with attachments, dictation, Send and Stop, shared by every phone screen that sends messages. |
| [`MobileScreen.tsx`](mobile/MobileScreen.tsx.md)     | The frame of the phone's screens: header with back link, title and connection state, scrolling body, bottom navigation. |
| [`ModelSheet.tsx`](mobile/ModelSheet.tsx.md)         | The phone's model picker: a button showing the current model that opens a searchable sheet of models. |
| [`PhoneOffer.tsx`](mobile/PhoneOffer.tsx.md)         | Banner on the desktop start page that offers the phone layout on phone-sized touch screens. |
| [`composerFiles.ts`](mobile/composerFiles.ts.md)     | Prepares the files of the phone's message box, shrinking large photos before they are sent to an agent. |
| [`drafts.ts`](mobile/drafts.ts.md)                   | Keeps the unsent message of each phone conversation, with its attached files and the one being sent. |
| [`routes.ts`](mobile/routes.ts.md)                   | The addresses of the phone UI's pages and the query parameters they carry. |
| [`screenTrail.ts`](mobile/screenTrail.ts.md)         | Tracks which phone screens were walked through, so Back returns to the previous one. |
| [`ui.tsx`](mobile/ui.tsx.md)                         | The phone screens' shared building blocks: sheets, list rows, segmented choices, buttons and performance marks. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/chat/`](chat.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/editor/diff/`](editor/diff.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/settings/`](settings.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/features/threads/`](threads.md)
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
| [`MobileScreen`](mobile/MobileScreen.tsx.md#interface-MobileScreen) | function | ×9 | ×22 | One phone page: header, a self-scrolling body, and the channel nav when it has no back link. | `src/frontend/features/mobile/MobileScreen.tsx:55-99` |
| [`CANVASES_HREF`](mobile/routes.ts.md#interface-CANVASES_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`EmptyNote`](mobile/ui.tsx.md#interface-EmptyNote) | function | ×3 | ×6 |  | `src/frontend/features/mobile/ui.tsx:250-252` |
| [`SESSIONS_HREF`](mobile/routes.ts.md#interface-SESSIONS_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`FACTORY_HREF`](mobile/routes.ts.md#interface-FACTORY_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:12` |
| [`WORKBENCH_HREF`](mobile/routes.ts.md#interface-WORKBENCH_HREF) | constant | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`WorkbenchTabs`](mobile/workbench/WorkbenchTabs.tsx.md#interface-WorkbenchTabs) | function | ×2 | ×2 |  | `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` |
| [`useShownSurface`](mobile/ui.tsx.md#interface-useShownSurface) | function | ×2 | ×2 | Report what a screen shows, with the `count` of what it lists; once `isReady` its content is painted, which ends… | `src/frontend/features/mobile/ui.tsx:29-32` |
| [`ArchitectureFileView`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:31-39` |
| [`ArchitectureFileView`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`BrowserOnly`](mobile/ui.tsx.md#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and… | `src/frontend/features/mobile/ui.tsx:56-59` |
| [`CanvasList`](mobile/canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` |
| [`CanvasViewer`](mobile/canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 | One canvas, read-only, fitted to the screen on first show. | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:51-129` |
| [`ChatConversation`](mobile/chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:149-198` |
| [`DiskFileScreen`](mobile/files/DiskFileScreen.tsx.md#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-39` |
| [`DocumentScreen`](mobile/workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:48-117` |
| [`FactoryHome`](mobile/factory/FactoryHome.tsx.md#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:67-76` |
| [`FilesHome`](mobile/files/FileBrowser.tsx.md#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:111-129` |
| [`FolderScreen`](mobile/files/FileBrowser.tsx.md#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:146-154` |
| [`MarkdownFileView`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×1 | ×1 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` |
| [`MarkdownFileView`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`MobileFileKind`](mobile/routes.ts.md#interface-MobileFileKind) | type | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`NewSession`](mobile/new/NewSession.tsx.md#interface-NewSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/new/NewSession.tsx:72-103` |
| [`NewSessionKind`](mobile/routes.ts.md#interface-NewSessionKind) | type | ×1 | ×2 | What the new-session screen starts. | `src/frontend/features/mobile/routes.ts:16` |
| [`PdfFileView`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×1 | ×1 | A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its… | `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` |
| [`PdfFileView`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`PhoneOffer`](mobile/PhoneOffer.tsx.md#interface-PhoneOffer) | function | ×1 | ×1 | Banner offering the phone UI on phone-sized screens, until dismissed. | `src/frontend/features/mobile/PhoneOffer.tsx:26-51` |
| [`ProjectScreen`](mobile/files/FileBrowser.tsx.md#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:185-210` |
| [`SessionsScreen`](mobile/sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 | Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and… | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:143-209` |
| [`TaskScreen`](mobile/factory/TaskScreen.tsx.md#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:47-118` |
| [`ThreadScreen`](mobile/thread/ThreadScreen.tsx.md#interface-ThreadScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadScreen.tsx:59-125` |
| [`WaveScreen`](mobile/factory/WaveScreen.tsx.md#interface-WaveScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/WaveScreen.tsx:65-111` |
| [`WorkbenchList`](mobile/workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents and the LaTeX in its folder, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:61-84` |
| [`canvasName`](mobile/canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` |
| [`useCanvasDocument`](mobile/canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` |
| [`useChatSession`](mobile/chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:82-206` |
| [`useFilePainted`](mobile/ui.tsx.md#interface-useFilePainted) | function | ×1 | ×1 | A file's content is painted: the end of its opening, or of the app's load. A failed load drops the opening. | `src/frontend/features/mobile/ui.tsx:35-44` |

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:55-99` · function · ×9 files · ×22 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```

One phone page: header, a self-scrolling body, and the channel nav when it has no back link.

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×3 files · ×4 uses

```ts
export const CANVASES_HREF
```

**`EmptyNote`** · `src/frontend/features/mobile/ui.tsx:250-252` · function · ×3 files · ×6 uses

```tsx
export function EmptyNote({ children }: { children: ReactNode })
```

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×3 files · ×4 uses

```ts
export const SESSIONS_HREF
```

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:12` · constant · ×2 files · ×2 uses

```ts
export const FACTORY_HREF
```

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_HREF
```

**`WorkbenchTabs`** · `src/frontend/features/mobile/workbench/WorkbenchTabs.tsx:12-23` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchTabs({ current }: { current: string })
```

**`useShownSurface`** · `src/frontend/features/mobile/ui.tsx:29-32` · function · ×2 files · ×2 uses

```tsx
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean })
```

Report what a screen shows, with the `count` of what it lists; once `isReady` its content is painted, which ends `app_load`.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:31-39` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:56-59` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and abilities
(microphone) in their first render, which the prerendered page cannot know.

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:51-129` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ document }: { document: CanvasDocument })
```

One canvas, read-only, fitted to the screen on first show.

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:149-198` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:19-39` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:48-117` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:67-76` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:111-129` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:146-154` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:51-60` · function · ×1 files · ×1 uses

```tsx
export function MarkdownFileView({ path }: { path: string })
```

A document at full width: rendered markdown, or the figure of a plot document.

**`MarkdownFileView`** · `src/frontend/features/mobile/files/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView)

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:6` · type · ×1 files · ×3 uses

```ts
export type MobileFileKind
```

**`NewSession`** · `src/frontend/features/mobile/new/NewSession.tsx:72-103` · function · ×1 files · ×1 uses

```tsx
export function NewSession({ kind: firstKind, repo, text }: NewSessionProps)
```

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:16` · type · ×1 files · ×2 uses

```ts
export type NewSessionKind
```

What the new-session screen starts.

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` · function · ×1 files · ×1 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its content.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView)

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:26-51` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```

Banner offering the phone UI on phone-sized screens, until dismissed.

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:185-210` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:143-209` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and project.

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:47-118` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```

**`ThreadScreen`** · `src/frontend/features/mobile/thread/ThreadScreen.tsx:59-125` · function · ×1 files · ×1 uses

```tsx
export function ThreadScreen({ threadId }: { threadId: string })
```

**`WaveScreen`** · `src/frontend/features/mobile/factory/WaveScreen.tsx:65-111` · function · ×1 files · ×1 uses

```tsx
export function WaveScreen({ repo, waveId }: { repo: string; waveId: string })
```

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:61-84` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents and the LaTeX in its folder, grouped by project.

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:82-206` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```

**`useFilePainted`** · `src/frontend/features/mobile/ui.tsx:35-44` · function · ×1 files · ×1 uses

```tsx
export function useFilePainted(isPainted: boolean, hasFailed = false)
```

A file's content is painted: the end of its opening, or of the app's load. A failed load drops the opening.
