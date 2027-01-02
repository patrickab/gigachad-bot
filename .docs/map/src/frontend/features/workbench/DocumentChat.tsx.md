# `src/frontend/features/workbench/DocumentChat.tsx`

The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads.

Used both by the workbench (the editing view of a file) and by files that are only viewed, such as PDFs. Each file, or LaTeX project as a whole, has its own set of linked agent threads; this panel shows one and lets the user switch, archive or start another.

Consumes:
- The state of the file's chat, which decides the thread shown and the message naming the file
- The backend's list of threads linked to the file
- The open editors of the shown thread (`features/editor/openDocuments`), saved before another thread takes its place

Provides:
- Text or images handed in from the file, such as a quote or a screenshot, go into the message draft
- A new session starts on the shown thread's model, or on the role's defaults before that is known
- The session menu, also used by the chat as a tab's main view: picking another thread or starting a new one happens only once the shown thread's editors are saved, and not when a save is refused

Facts:
- The thread list is read each time the menu opens, because a new thread announces no list change
- Archiving the thread of the file's chat starts a new one
- The header is drawn by the thread view but placed in the panel's top row through a portal
- While a PDF's text is still being extracted, a note stands in for a thread that still has to be told its file; a thread that knows it shows

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/pi/OtherSessions.tsx`](../pi/OtherSessions.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../pi/useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/useThreadWork.ts`](../threads/useThreadWork.ts.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchNotes.tsx`](WorkbenchNotes.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentFrame.tsx`](DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentChat`](#interface-DocumentChat) | function | ×2 | ×2 | One file's chat in the tab's file panel. | `src/frontend/features/workbench/DocumentChat.tsx:192-199` |
| [`SessionMenu`](#interface-SessionMenu) | function | ×1 | ×1 | The menu of the file's threads and of other sessions to go on with, and a New session button. Archiving the shown… | `src/frontend/features/workbench/DocumentChat.tsx:33-120` |
| [`threadOf`](#interface-threadOf) | function | ×1 | ×1 | The open thread of `chat`, null while it opens or may not be sent anything yet. | `src/frontend/features/workbench/DocumentChat.tsx:133-135` |

<a id="interface-DocumentChat"></a>

**`DocumentChat`** · `src/frontend/features/workbench/DocumentChat.tsx:192-199` · function · ×2 files · ×2 uses

```tsx
export function DocumentChat({ width, onClose, ...thread }: DocumentThreadProps & { width?: number; onClose: () => void })
```

One file's chat in the tab's file panel.

<a id="interface-SessionMenu"></a>

**`SessionMenu`** · `src/frontend/features/workbench/DocumentChat.tsx:33-120` · function · ×1 files · ×1 uses

```tsx
export function SessionMenu({ chat, shownThreadId, onNew }: { chat: DocumentChatState; shownThreadId: string | undefined; onNew: () => void })
```

The menu of the file's threads and of other sessions to go on with, and a New session button. Archiving the shown thread starts a new one. Another thread takes the place of `shownThreadId` once the editors in that are saved.

<a id="interface-threadOf"></a>

**`threadOf`** · `src/frontend/features/workbench/DocumentChat.tsx:133-135` · function · ×1 files · ×1 uses

```tsx
export function threadOf({ opened, pending, lead, onLeadSent }: DocumentChatState): ShownThread | null
```

The open thread of `chat`, null while it opens or may not be sent anything yet.
