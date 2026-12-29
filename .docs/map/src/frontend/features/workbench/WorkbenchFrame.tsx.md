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

- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBar.tsx`](../../components/ui/top-bar/TopBar.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](snapWorkbenchView.tsx.md)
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
| [`EditorNote`](#interface-EditorNote) | function | ×6 | ×16 | A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`. | `src/frontend/features/workbench/WorkbenchFrame.tsx:103-105` |
| [`WorkbenchFrame`](#interface-WorkbenchFrame) | function | ×2 | ×2 | Neovim's page and the rendered pane side by side or alone, the chat drawer on the right. A hidden pane stays mounted. A… | `src/frontend/features/workbench/WorkbenchFrame.tsx:17-89` |
| [`PanePage`](#interface-PanePage) | function | ×1 | ×2 | A page of the split, sized by `layout` and centered in its pane. | `src/frontend/features/workbench/WorkbenchFrame.tsx:92-100` |
| [`WorkbenchNotice`](#interface-WorkbenchNotice) | function | ×1 | ×2 |  | `src/frontend/features/workbench/WorkbenchFrame.tsx:107-109` |

<a id="interface-EditorNote"></a>

**`EditorNote`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:103-105` · function · ×6 files · ×16 uses

```tsx
export function EditorNote({ children, className, role }: { children: ReactNode; className?: string; role?: "status" })
```

A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`.

<a id="interface-WorkbenchFrame"></a>

**`WorkbenchFrame`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:17-89` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchFrame({ view: workbenchView, onViewChange, editor, renderPane, chat, status, center, snap }: {
  /** Ignored without an editor, which shows `render`. */
  view: WorkbenchView
  onViewChange: (view: WorkbenchView) => void
  /** Neovim's page content. Null: no editor pane, no view switch, the pane takes the width. */
  editor: ReactNode | null
  /** Draws inside a box of Neovim's page height, so `top` and `bottom` are 0. */
  renderPane: (layout: PaneLayout) => ReactNode
  chat: ReactNode
  status?: ReactNode
  center?: ReactNode
  /** Without it the document cannot leave the tab. */
  snap?: WorkbenchSnap
})
```

Neovim's page and the rendered pane side by side or alone, the chat drawer on the right. A hidden pane stays mounted.
A document that left the tab (`snap.isFramed`) shows one pane in its frame, the tab then shows `chat` alone.

<a id="interface-PanePage"></a>

**`PanePage`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:92-100` · function · ×1 files · ×2 uses

```tsx
export function PanePage({ layout, children }: { layout: PaneLayout; children: ReactNode })
```

A page of the split, sized by `layout` and centered in its pane.

<a id="interface-WorkbenchNotice"></a>

**`WorkbenchNotice`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:107-109` · function · ×1 files · ×2 uses

```tsx
export function WorkbenchNotice({ children }: { children: ReactNode })
```
