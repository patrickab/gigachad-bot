# `src/frontend/features/workbench/WorkbenchFrame.tsx`

The layout of a workbench: editor page and rendered pane side by side, the chat drawer and the top bar controls.

Consumes:
- The chosen view, held by the owner so that it can bring a hidden pane back itself
- The top bar's slots for the view switch, status and centre controls

Provides:
- Both panes line up in width and height
- The small shared pieces of a workbench: a centred page, a quiet note and a notice

Invariants:
- A hidden pane is hidden by style and stays mounted, so Neovim keeps its session and the pane its state
- Without an editor the rendered pane is always shown and there is no view switch

Facts:
- The side padding must sit outside the measured area, because the size measurement reads the content box
- The rendered pane gets zero top and bottom offsets, since its box is already placed below the top bar

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/center.ts`](../../components/ui/center.ts.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/workbench/JoinedHalves.tsx`](JoinedHalves.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](arrangement.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](snapWorkbenchView.tsx.md)
- [`src/frontend/features/workbench/useScaledWhileResizing.ts`](useScaledWhileResizing.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorNote`](#interface-EditorNote) | function | ×6 | ×14 | A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`. | `src/frontend/features/workbench/WorkbenchFrame.tsx:246-248` |
| [`WorkbenchFrame`](#interface-WorkbenchFrame) | function | ×2 | ×2 | The parts of a workbench where `places` puts them. The document's halves stay mounted wherever they go, also out of… | `src/frontend/features/workbench/WorkbenchFrame.tsx:78-219` |
| [`WorkbenchNotice`](#interface-WorkbenchNotice) | function | ×2 | ×4 |  | `src/frontend/features/workbench/WorkbenchFrame.tsx:250-252` |
| [`PanePage`](#interface-PanePage) | function | ×1 | ×2 | A page sized by `layout` and centered in its pane. | `src/frontend/features/workbench/WorkbenchFrame.tsx:235-243` |

<a id="interface-EditorNote"></a>

**`EditorNote`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:246-248` · function · ×6 files · ×14 uses

```tsx
export function EditorNote({ children, className, role }: { children: ReactNode; className?: string; role?: "status" })
```

A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`.

<a id="interface-WorkbenchFrame"></a>

**`WorkbenchFrame`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:78-219` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchFrame({ places, framedView, onFramedViewChange, title, editor: renderEditor, renderPane, renderChat, status, editorActions, snap }: {
  places: WorkbenchPlaces
  framedView: FramedView
  onFramedViewChange: (view: FramedView) => void
  title: string
  /** Neovim's page content. Null: there is no editor to open. */
  editor: ((layout: PaneLayout) => ReactNode) | null
  /** Draws inside a box of Neovim's page height, so `top` and `bottom` are 0. */
  renderPane: (layout: PaneLayout) => ReactNode
  renderChat: (place: ChatPlace) => ReactNode
  /** What the document says of itself, e.g. its build. It stays with the document. */
  status?: ReactNode
  /** Controls that write into the editor, shown with it. */
  editorActions?: ReactNode
  snap: WorkbenchSnap
})
```

The parts of a workbench where `places` puts them. The document's halves stay mounted wherever they go, also out of view.
A document that left the tab (`snap.isFramed`) shows one half in its frame, the tab then shows the chat alone.

<a id="interface-WorkbenchNotice"></a>

**`WorkbenchNotice`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:250-252` · function · ×2 files · ×4 uses

```tsx
export function WorkbenchNotice({ children }: { children: ReactNode })
```

<a id="interface-PanePage"></a>

**`PanePage`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:235-243` · function · ×1 files · ×2 uses

```tsx
export function PanePage({ layout, children }: { layout: PaneLayout; children: ReactNode })
```

A page sized by `layout` and centered in its pane.
