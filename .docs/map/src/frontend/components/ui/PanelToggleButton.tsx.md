# `src/frontend/components/ui/PanelToggleButton.tsx`

Icon button that opens or closes a side panel, its icon and name following side and state.

Provides:
- Separate accessible names for opening and closing, given by the owner of the panel

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../../features/pi/useThreadFindings.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../../features/pi/useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PanelToggleButton`](#interface-PanelToggleButton) | function | ×4 | ×7 | Icon button toggling the panel on `side`: its close icon while `open`, its open icon otherwise. | `src/frontend/components/ui/PanelToggleButton.tsx:9-26` |
| [`TopBarPanelButton`](#interface-TopBarPanelButton) | function | ×4 | ×4 | Opens a side panel from a pill of the top bar. | `src/frontend/components/ui/PanelToggleButton.tsx:31-37` |

<a id="interface-PanelToggleButton"></a>

**`PanelToggleButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:9-26` · function · ×4 files · ×7 uses

```tsx
export function PanelToggleButton({ open, onClick, openLabel, closeLabel, side = "right" }: {
  open: boolean
  onClick: () => void
  openLabel: string
  closeLabel: string
  side?: "left" | "right"
})
```

Icon button toggling the panel on `side`: its close icon while `open`, its open icon otherwise.

<a id="interface-TopBarPanelButton"></a>

**`TopBarPanelButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:31-37` · function · ×4 files · ×4 uses

```tsx
export function TopBarPanelButton({ icon: Icon, label, onClick }: { icon: LucideIcon; label: string; onClick: () => void })
```

Opens a side panel from a pill of the top bar.
