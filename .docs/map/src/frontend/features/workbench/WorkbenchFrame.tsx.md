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

- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorNote`](#interface-EditorNote) | function | ×2 | ×8 | A quiet centered note in Neovim's page ("Loading…", load errors, "Neovim is not enabled."). | `src/frontend/features/workbench/WorkbenchFrame.tsx:117-119` |
| [`WorkbenchFrame`](#interface-WorkbenchFrame) | function | ×2 | ×2 | The workbench layout: Neovim's page and the rendered pane share the width, top and bottom edge, the chat drawer on the… | `src/frontend/features/workbench/WorkbenchFrame.tsx:27-103` |
| [`PanePage`](#interface-PanePage) | function | ×1 | ×2 | A page of the split: `layout.width` wide and `layout.height` tall below the top bar, centered in its pane. Neovim's and… | `src/frontend/features/workbench/WorkbenchFrame.tsx:106-114` |
| [`WorkbenchNotice`](#interface-WorkbenchNotice) | function | ×1 | ×2 | A notice in the top bar's status, e.g. why something beside the editor did not work. | `src/frontend/features/workbench/WorkbenchFrame.tsx:122-124` |

<a id="interface-EditorNote"></a>

**`EditorNote`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:117-119` · function · ×2 files · ×8 uses

```tsx
export function EditorNote({ children }: { children: ReactNode })
```

A quiet centered note in Neovim's page ("Loading…", load errors, "Neovim is not enabled.").

<a id="interface-WorkbenchFrame"></a>

**`WorkbenchFrame`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:27-103` · function · ×2 files · ×2 uses

```tsx
export function WorkbenchFrame({ view: workbenchView, onViewChange, editor, renderPane, chat, status, center, raised = false, snap }: {
  /** The chosen view, `render` whatever it is without an editor. */
  view: WorkbenchView
  onViewChange: (view: WorkbenchView) => void
  /** Neovim's page content. Null: no editor pane, no view switch, the pane takes the width. */
  editor: ReactNode | null
  /** The rendered pane, laid out against Neovim's page inside a box of the page's height (`top` and `bottom` are 0). */
  renderPane: (layout: PaneLayout) => ReactNode
  /** The chat drawer, `<WorkbenchChat .../>`. */
  chat: ReactNode
  /** After the view switch in the `workbenchStatus` top-bar slot. */
  status?: ReactNode
  /** Controls in the `center` top-bar slot. */
  center?: ReactNode
  /** Lift the status and center pills off the bar (`chip-raised`), like the notebook's controls. */
  raised?: boolean
  /** Where the document shows; without it the document stays in the tab. */
  snap?: WorkbenchSnap
})
```

The workbench layout: Neovim's page and the rendered pane share the width, top and bottom edge, the chat drawer on the right.

- A single pane's page can be resized by dragging its edges (`PageResizeHandles`), split view keeps both at the default width
- A hidden pane stays mounted, so Neovim keeps its session and the pane its state
- The rendered pane scrolls inside its box, below the top bar, so both panes keep the same height. The box clips to the page's width with the pages' rounded corners, so a page cut at the box's edge keeps them
- The view switch and `status` render into the top bar's `workbenchStatus` slot, `center` into its `center` slot, lifted off the bar with `raised`
- The owner holds the view (`useWorkbenchView`), so it can bring a hidden pane back itself
- With `snap` the document can leave the tab for a window or panel (`isFramed`): one pane without margins, the switch in the frame's bar, `status` and `center` in a row below it. The tab then shows `chat` alone

<a id="interface-PanePage"></a>

**`PanePage`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:106-114` · function · ×1 files · ×2 uses

```tsx
export function PanePage({ layout, children }: { layout: PaneLayout; children: ReactNode })
```

A page of the split: `layout.width` wide and `layout.height` tall below the top bar, centered in its pane. Neovim's and the notebook's, so both sides line up.

<a id="interface-WorkbenchNotice"></a>

**`WorkbenchNotice`** · `src/frontend/features/workbench/WorkbenchFrame.tsx:122-124` · function · ×1 files · ×2 uses

```tsx
export function WorkbenchNotice({ children }: { children: ReactNode })
```

A notice in the top bar's status, e.g. why something beside the editor did not work.
