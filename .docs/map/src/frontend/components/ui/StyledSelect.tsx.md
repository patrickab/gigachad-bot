# `src/frontend/components/ui/StyledSelect.tsx`

The app's own dropdown select, as a boxed form field or as plain inline text.

Consumes:
- The app's stack of Escape handlers, joined while the list is open and the select is not disabled

Provides:
- Keyboard choice from the trigger: arrows open the list, then change the value; Home and End pick the ends directly
- Escape closes an open list wherever the focus is, except in a terminal, and reaches nothing around it, such as the dialog holding the select
- Escape with the focus inside the select puts it back on the trigger; focus elsewhere stays where it is

State:
- Whether the list is open, local

Facts:
- Every pick closes the list, arrow keys included: a second arrow press opens it again
- The Escape layer takes the key in the window's capture phase, so a key handler on the select's own box would not see it
- The list is placed in the trigger's box, not in a portal, so a clipping ancestor cuts it off
- The class prop styles only the inline variant and is ignored for the box
- The inline variant sits on diagram nodes, so lifting its list into the top layer would need a check under the diagram's scaling

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](../../features/store/StoreTabView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StyledSelect`](#interface-StyledSelect) | function | ×13 | ×16 | Dropdown select with keyboard control: on the closed select the up and down arrows open the list, Home and End pick at… | `src/frontend/components/ui/StyledSelect.tsx:24-74` |

<a id="interface-StyledSelect"></a>

**`StyledSelect`** · `src/frontend/components/ui/StyledSelect.tsx:24-74` · function · ×13 files · ×16 uses

```tsx
export function StyledSelect({ options, value, onChange, ariaLabel = "Select option", variant = "box", className, disabled = false, quiet = false }: StyledSelectProps)
```

Dropdown select with keyboard control: on the closed select the up and down arrows open the list, Home and End pick at once.
