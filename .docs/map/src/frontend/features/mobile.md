# `src/frontend/features/mobile`

The phone UI's screens: agent sessions, chats, canvases and workbench documents, built for touch and small displays.

The pages under `/m` show these screens. They use the same backend data, thread state and chat history as the desktop, so work started on one device continues on the other. A saved chat is read once when it opens; if another device continued it since, the phone adds its own turn after the stored ones when it saves and then shows them all. The phone shows files and canvases read-only and leaves editing them to the desktop or to an agent asked in the chat.

The shared frame in `MobileScreen.tsx` sets up the data layer for the phone as its module loads and offers the navigation between the start lists. A list links to a page through the addresses in `routes.ts`, which carry the id in the query string because the app is a static export; the page reads the id back, and a hook or view from here loads the content. Agent threads and saved chats share the message field in `MobileComposer.tsx`: it collects the text and, while an agent thread runs, the choice between steering the agent and a follow-up, while the conversation decides what sending and stopping mean. The field empties when a send starts, and a send the conversation rejects puts its text back in front of what was typed since. The text does not come back when a message an outdated engine refused is held for later, nor when a saved chat's request fails after it went out.

## Boundaries

- The desktop's diagram editor may not be imported here; the phone draws diagrams with its own read-only view
- A phone page that makes requests must render the shared frame, or they run before the data layer is configured; the `/m` entry page only redirects and does without
- Used by the phone pages under `app/m`, and by the desktop start page for the banner that offers the phone UI

## Where to change

- Add a phone page or a parameter to an existing address: `src/frontend/features/mobile/MobileScreen.tsx`, `src/frontend/features/mobile/routes.ts`
- Change how messages or tool calls look on the phone, in agent threads and saved chats alike: `src/frontend/features/mobile/thread`
- Change how a file opened from a canvas or the workbench is displayed: `src/frontend/features/mobile/files`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`canvas/`](mobile/canvas.md)                        | Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom. |
| [`chat/`](mobile/chat.md)                            | Saved chats on the phone: read a conversation, continue it and choose the model that answers. |
| [`files/`](mobile/files.md)                          | Read-only, full-screen views of a file on the phone: architecture diagram, Markdown document, saved plot or PDF. |
| [`sessions/`](mobile/sessions.md)                    | The phone's start list: agent sessions and chats in one list, newest first, searchable by content. |
| [`thread/`](mobile/thread.md)                        | An agent's conversation on the phone: live transcript, its questions to the user, message field and model choice. |
| [`workbench/`](mobile/workbench.md)                  | Workbench documents on the phone: a list by project, and a read-only page per document with its agent chat. |
| [`MobileComposer.tsx`](mobile/MobileComposer.tsx.md) | The phone's message field with Send and Stop, shared by agent threads and chats. |
| [`MobileScreen.tsx`](mobile/MobileScreen.tsx.md)     | The frame of the phone's screens: header with back link, title and connection state, scrolling body, bottom navigation. |
| [`PhoneOffer.tsx`](mobile/PhoneOffer.tsx.md)         | Banner on the desktop start page that offers the phone layout on phone-sized touch screens. |
| [`routes.ts`](mobile/routes.ts.md)                   | The addresses of the phone UI's pages and the query parameters they carry. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/`](../app.md)
- [`src/frontend/app/m/`](../app/m.md)
- [`src/frontend/app/m/canvas/`](../app/m/canvas.md)
- [`src/frontend/app/m/canvases/`](../app/m/canvases.md)
- [`src/frontend/app/m/chat/`](../app/m/chat.md)
- [`src/frontend/app/m/document/`](../app/m/document.md)
- [`src/frontend/app/m/file/`](../app/m/file.md)
- [`src/frontend/app/m/sessions/`](../app/m/sessions.md)
- [`src/frontend/app/m/thread/`](../app/m/thread.md)
- [`src/frontend/app/m/workbench/`](../app/m/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileScreen`](mobile/MobileScreen.tsx.md#interface-MobileScreen) | function | ×8 | ×22 | One phone page: header, a self-scrolling body, and the channel nav when it has no back link. | `src/frontend/features/mobile/MobileScreen.tsx:36-55` |
| [`SESSIONS_HREF`](mobile/routes.ts.md#interface-SESSIONS_HREF) | constant | ×3 | ×5 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`CANVASES_HREF`](mobile/routes.ts.md#interface-CANVASES_HREF) | constant | ×2 | ×3 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`ArchitectureFileView`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | function | ×1 | ×1 | An architecture window's saved view, read-only, at full size. | `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` |
| [`ArchitectureFileView`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/ArchitectureFileView.tsx | `src/frontend/features/mobile/files/index.ts:2` |
| [`CanvasList`](mobile/canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:30-41` |
| [`CanvasViewer`](mobile/canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 | One canvas, read-only, fitted to the screen on first show. | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:50-128` |
| [`ChatConversation`](mobile/chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` |
| [`DocumentScreen`](mobile/workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:37-79` |
| [`MarkdownFileView`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | function | ×1 | ×1 | A document at full width: rendered markdown, or the figure of a plot document. | `src/frontend/features/mobile/files/MarkdownFileView.tsx:31-41` |
| [`MarkdownFileView`](mobile/files/MarkdownFileView.tsx.md#interface-MarkdownFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/MarkdownFileView.tsx | `src/frontend/features/mobile/files/index.ts:3` |
| [`MobileFileKind`](mobile/routes.ts.md#interface-MobileFileKind) | type | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`PdfFileView`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | function | ×1 | ×1 | A PDF at phone width with pinch and button zoom. | `src/frontend/features/mobile/files/PdfFileView.tsx:27-80` |
| [`PdfFileView`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView) | re-export | ×1 | ×1 | from src/frontend/features/mobile/files/PdfFileView.tsx | `src/frontend/features/mobile/files/index.ts:4` |
| [`PhoneOffer`](mobile/PhoneOffer.tsx.md#interface-PhoneOffer) | function | ×1 | ×1 | Banner offering the phone UI on phone-sized screens, until dismissed. | `src/frontend/features/mobile/PhoneOffer.tsx:26-51` |
| [`SessionList`](mobile/sessions/SessionList.tsx.md#interface-SessionList) | function | ×1 | ×1 | Agent sessions and chats, newest first, searchable across both. | `src/frontend/features/mobile/sessions/SessionList.tsx:79-103` |
| [`ThreadConversation`](mobile/thread/ThreadConversation.tsx.md#interface-ThreadConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadConversation.tsx:77-142` |
| [`WORKBENCH_HREF`](mobile/routes.ts.md#interface-WORKBENCH_HREF) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`WorkbenchList`](mobile/workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:45-56` |
| [`canvasName`](mobile/canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:24-27` |
| [`useCanvasDocument`](mobile/canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:24-62` |
| [`useChatSession`](mobile/chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:53-110` |

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:36-55` · function · ×8 files · ×22 uses

```tsx
export function MobileScreen({ title, back, actions, children }: MobileScreenProps)
```

One phone page: header, a self-scrolling body, and the channel nav when it has no back link.

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×3 files · ×5 uses

```ts
export const SESSIONS_HREF
```

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×2 files · ×3 uses

```ts
export const CANVASES_HREF
```

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/ArchitectureFileView.tsx:30-37` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureFileView({ path }: { path: string })
```

An architecture window's saved view, read-only, at full size.

**`ArchitectureFileView`** · `src/frontend/features/mobile/files/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](mobile/files/ArchitectureFileView.tsx.md#interface-ArchitectureFileView)

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:30-41` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:50-128` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ document }: { document: CanvasDocument })
```

One canvas, read-only, fitted to the screen on first show.

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:37-79` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).

**`MarkdownFileView`** · `src/frontend/features/mobile/files/MarkdownFileView.tsx:31-41` · function · ×1 files · ×1 uses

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

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:27-80` · function · ×1 files · ×1 uses

```tsx
export function PdfFileView({ path }: { path: string })
```

A PDF at phone width with pinch and button zoom.

**`PdfFileView`** · `src/frontend/features/mobile/files/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/mobile/files/PdfFileView.tsx`](mobile/files/PdfFileView.tsx.md#interface-PdfFileView)

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:26-51` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```

Banner offering the phone UI on phone-sized screens, until dismissed.

**`SessionList`** · `src/frontend/features/mobile/sessions/SessionList.tsx:79-103` · function · ×1 files · ×1 uses

```tsx
export function SessionList()
```

Agent sessions and chats, newest first, searchable across both.

**`ThreadConversation`** · `src/frontend/features/mobile/thread/ThreadConversation.tsx:77-142` · function · ×1 files · ×1 uses

```tsx
export function ThreadConversation({ threadId, beforeSend, onSent }: ThreadConversationProps)
```

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×1 files · ×1 uses

```ts
export const WORKBENCH_HREF
```

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:45-56` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents, grouped by project.

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:24-62` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:53-110` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
