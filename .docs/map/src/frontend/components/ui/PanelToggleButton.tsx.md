# `src/frontend/components/ui/PanelToggleButton.tsx`

Icon button that opens or closes a side panel, its icon and name following side and state.

Provides:
- Separate accessible names for opening and closing, given by the owner of the panel

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](StatusDot.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PanelToggleButton`](#interface-PanelToggleButton) | function | ×4 | ×7 | Icon button toggling the panel on `side`: its close icon while `open`, its open icon otherwise. | `src/frontend/components/ui/PanelToggleButton.tsx:11-28` |
| [`TopBarPanelButton`](#interface-TopBarPanelButton) | function | ×1 | ×1 | Shows one panel from a pill of a bar: `isShown` marks the panel in view, `isActive` puts a dot on one something works… | `src/frontend/components/ui/PanelToggleButton.tsx:33-40` |

<a id="interface-PanelToggleButton"></a>

**`PanelToggleButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:11-28` · function · ×4 files · ×7 uses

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

**`TopBarPanelButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:33-40` · function · ×1 files · ×1 uses

```tsx
export function TopBarPanelButton({ icon: Icon, label, isShown, isActive = false, onClick }: { icon: LucideIcon; label: string; isShown: boolean; isActive?: boolean; onClick: () => void })
```

Shows one panel from a pill of a bar: `isShown` marks the panel in view, `isActive` puts a dot on one something works in.
