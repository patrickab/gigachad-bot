# `src/frontend/components/ui/ViewSwitch.tsx`

Segmented switch between a few views or modes, one pressed button per option.

Provides:
- Works for text and for boolean values; every part's look can be replaced

Invariants:
- Option labels must be unique: they key the buttons

Facts:
- Class props replace the defaults instead of adding to them

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/EditorViewSwitch.tsx`](../../features/editor/EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramTools.tsx`](../../features/editor/canvas/diagram/DiagramTools.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../features/factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](../../features/pi/factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../features/pi/session-page/SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ViewSwitch`](#interface-ViewSwitch) | function | ×14 | ×19 |  | `src/frontend/components/ui/ViewSwitch.tsx:11-36` |
| [`ROW_SWITCH_CLASSES`](#interface-ROW_SWITCH_CLASSES) | constant | ×7 | ×7 | The look of a switch in a sidebar's row: text alone, the chosen option brighter. | `src/frontend/components/ui/ViewSwitch.tsx:5-9` |

<a id="interface-ViewSwitch"></a>

**`ViewSwitch`** · `src/frontend/components/ui/ViewSwitch.tsx:11-36` · function · ×14 files · ×19 uses

```tsx
export function ViewSwitch<T extends string | boolean>({ label = "Show as", value, onChange, options, className = "flex gap-px rounded-md bg-surface p-0.5", buttonClass = "rounded px-2 py-0.5 text-xs transition-colors", activeClass = "bg-surface-elevated text-ink", inactiveClass = "text-ink-subtle hover:text-ink" }: {
  label?: string
  value: T
  onChange: (value: T) => void
  options: readonly (readonly [T, string])[]
  className?: string
  buttonClass?: string
  activeClass?: string
  inactiveClass?: string
})
```

<a id="interface-ROW_SWITCH_CLASSES"></a>

**`ROW_SWITCH_CLASSES`** · `src/frontend/components/ui/ViewSwitch.tsx:5-9` · constant · ×7 files · ×7 uses

```tsx
export const ROW_SWITCH_CLASSES
```

The look of a switch in a sidebar's row: text alone, the chosen option brighter.
