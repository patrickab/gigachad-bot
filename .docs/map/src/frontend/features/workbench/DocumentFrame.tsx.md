# `src/frontend/features/workbench/DocumentFrame.tsx`

Lays out a LaTeX document or notebook: its page or its editor in the center, its chat beside it in the right panel.

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentFrame`](#interface-DocumentFrame) | function | ×2 | ×2 | Shows one half of the document at a time, `view`. Pages may run on under the top bar, the editor takes all the room… | `src/frontend/features/workbench/DocumentFrame.tsx:62-108` |
| [`useDocumentChatPanel`](#interface-useDocumentChatPanel) | function | ×2 | ×2 | The chat beside document `key`, open until the user closes it there. | `src/frontend/features/workbench/DocumentFrame.tsx:51-59` |
| [`useDocumentView`](#interface-useDocumentView) | function | ×2 | ×2 | Which half of document `key` shows. Another document opens on its page. | `src/frontend/features/workbench/DocumentFrame.tsx:45-48` |
| [`DocumentPart`](#interface-DocumentPart) | type | ×0 | ×0 |  | `src/frontend/features/workbench/DocumentFrame.tsx:19` |

<a id="interface-DocumentFrame"></a>

**`DocumentFrame`** · `src/frontend/features/workbench/DocumentFrame.tsx:62-108` · function · ×2 files · ×2 uses

```tsx
export function DocumentFrame({ view: chosenView, onViewChange, renderName, editor, renderPane, status, tools, chat, chatPanel, modelProps }: {
  /** Ignored without an editor, which shows `render`. */
  view: DocumentPart
  onViewChange: (view: DocumentPart) => void
  /** What the rendered half is called, e.g. "PDF". */
  renderName: string
  /** Null: there is no editor to show. */
  editor: ReactNode | null
  renderPane: (layout: PaneLayout) => ReactNode
  /** What the document says of itself, e.g. its build. */
  status?: ReactNode
  /** What is rarely needed: the top bar unfolds it on demand. */
  tools?: ReactNode
  chat: WorkbenchChatState
  chatPanel: ReturnType<typeof useDocumentChatPanel>
  modelProps: PiCatalogProps
})
```

Shows one half of the document at a time, `view`. Pages may run on under the top bar, the editor takes all the room below it.

<a id="interface-useDocumentChatPanel"></a>

**`useDocumentChatPanel`** · `src/frontend/features/workbench/DocumentFrame.tsx:51-59` · function · ×2 files · ×2 uses

```tsx
export function useDocumentChatPanel(key: string)
```

The chat beside document `key`, open until the user closes it there.

<a id="interface-useDocumentView"></a>

**`useDocumentView`** · `src/frontend/features/workbench/DocumentFrame.tsx:45-48` · function · ×2 files · ×2 uses

```tsx
export function useDocumentView(key: string): [view: DocumentPart, setView: (view: DocumentPart) => void]
```

Which half of document `key` shows. Another document opens on its page.

<a id="interface-DocumentPart"></a>

**`DocumentPart`** · `src/frontend/features/workbench/DocumentFrame.tsx:19` · type · ×0 files · ×0 uses

```tsx
export type DocumentPart
```
