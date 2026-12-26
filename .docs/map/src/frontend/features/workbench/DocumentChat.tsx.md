# `src/frontend/features/workbench/DocumentChat.tsx`

The chat panel beside an open file: the file's agent thread, its model controls and the menu of its earlier threads.

Used both by the workbench (the editing view of a file) and by files that are only viewed, such as PDFs. Each file, or LaTeX project as a whole, has its own set of linked agent threads; this panel shows one and lets the user switch, archive or start another.

Consumes:
- The state of the file's chat, which decides the thread shown and the message naming the file
- The backend's list of threads linked to the file

Provides:
- Text or images handed in from the file, such as a quote or a screenshot, go into the message draft
- A new session starts on the shown thread's model, or on the role's defaults before that is known

Facts:
- The thread list is read each time the menu opens, because a new thread announces no list change
- Archiving the shown thread starts a new one
- The header is drawn by the thread view but placed in the panel's top row through a portal
- While a PDF's text is still being extracted, a note stands in for a thread that still has to be told its file; a thread that knows it shows

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../pi/useUnmergedConfirmation.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentChat`](#interface-DocumentChat) | function | ×2 | ×2 | One file's chat (`useDocumentChat`) in the tab's file panel: the docked `ThreadView` below a compact header. | `src/frontend/features/workbench/DocumentChat.tsx:129-169` |
| [`SessionMenu`](#interface-SessionMenu) | function | ×1 | ×1 | The file's threads and a button starting a new one, for the chat panel's header. | `src/frontend/features/workbench/DocumentChat.tsx:38-118` |

<a id="interface-DocumentChat"></a>

**`DocumentChat`** · `src/frontend/features/workbench/DocumentChat.tsx:129-169` · function · ×2 files · ×2 uses

```tsx
export function DocumentChat({ chat, width, onClose, modelProps, insertion, onInserted, outgoing }: {
  chat: DocumentChatState
  width: number
  onClose: () => void
  modelProps: PiCatalogProps
  insertion?: PiInsertion | null
  onInserted?: () => void
  outgoing?: OutgoingText | null
})
```

One file's chat (`useDocumentChat`) in the tab's file panel: the docked `ThreadView` below a compact header.

- The header (`PiPanelBar` in the panel's top row) shows the thread's live dot, harness, thinking, model (the chats' dropdown over `modelProps`)
  and context readout, then the file's threads and New session
- A new thread starts on the shown thread's model and thinking level
- `insertion` (a quote, a canvas screenshot) goes into the composer once the thread is ready
- A PDF whose text is still extracted shows that instead of the thread until it is ready (`pending`); one whose extraction failed says so above the thread

<a id="interface-SessionMenu"></a>

**`SessionMenu`** · `src/frontend/features/workbench/DocumentChat.tsx:38-118` · function · ×1 files · ×1 uses

```tsx
export function SessionMenu({ chat, onNew }: { chat: DocumentChatState; onNew: () => void })
```

The file's threads and a button starting a new one, for the chat panel's header.

- The list loads each time the menu opens (a new thread announces no list change): the file's linked threads, newest first
- The trash button archives a thread, archiving the shown one starts a new thread
