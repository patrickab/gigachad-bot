# `src/frontend/components/ui/PanelToggleButton.tsx`

Icon button that opens or closes a side panel, its icon and name following side and state.

Provides:
- Separate accessible names for opening and closing, given by the owner of the panel

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](SidebarTakeover.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/navigation/SidebarToggleButton.tsx`](../../features/navigation/SidebarToggleButton.tsx.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](../../features/workbench/DocumentFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PanelToggleButton`](#interface-PanelToggleButton) | function | ×6 | ×8 |  | `src/frontend/components/ui/PanelToggleButton.tsx:9-26` |

<a id="interface-PanelToggleButton"></a>

**`PanelToggleButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:9-26` · function · ×6 files · ×8 uses

```tsx
export function PanelToggleButton({ open, onClick, openLabel, closeLabel, side = "right" }: {
  open: boolean
  onClick: () => void
  openLabel: string
  closeLabel: string
  side?: "left" | "right"
})
```
