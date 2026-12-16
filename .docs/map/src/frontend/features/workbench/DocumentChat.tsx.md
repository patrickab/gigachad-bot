# `src/frontend/features/workbench/DocumentChat.tsx`

?

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/fileLead.ts`](fileLead.ts.md)
- [`src/frontend/features/workbench/useDocumentChat.ts`](useDocumentChat.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentChat`](#interface-DocumentChat) | function | ×2 | ×2 | One file's Pi chat (`useDocumentChat`) in the tab's file panel: `PiSessionView` below a compact header. | `src/frontend/features/workbench/DocumentChat.tsx:124-163` |

<a id="interface-DocumentChat"></a>

**`DocumentChat`** · `src/frontend/features/workbench/DocumentChat.tsx:124-163` · function · ×2 files · ×2 uses

```tsx
export function DocumentChat({ chat, width, onClose, modelProps, insertion, onInserted }: {
  chat: DocumentChatState
  width: number
  onClose: () => void
  modelProps: PiCatalogProps
  insertion?: PiInsertion | null
  onInserted?: () => void
})
```

One file's Pi chat (`useDocumentChat`) in the tab's file panel: `PiSessionView` below a compact header.

- The header (`PiPanelBar` in the panel's top row) shows the session's live dot, thinking, model (the chats' dropdown over `modelProps`), name and
  context readout, then the file's sessions and New session
- A new session starts on the shown session's model and thinking level
- `insertion` (a quote, a canvas screenshot) goes into the composer once the session is ready
- A PDF whose text is still extracted shows that instead of the session until it is ready (`pending`)
