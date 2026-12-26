# `src/frontend/components/ui/PillTabs.tsx`

A row of pill buttons to choose one option, usable as plain toggles or as accessible tabs.

Consumes:
- In tab mode an id prefix and the id of the one panel all tabs control

Provides:
- Tab mode with arrow, Home and End keys that focus and select at once
- Optional close buttons right after a pill

Invariants:
- Tab ids are the prefix plus the option's value: a panel labels itself with that id

Facts:
- Disabling applies to the whole row, not to single pills
- When the value matches no option the first tab stays reachable by keyboard
- Key navigation selects by clicking the focused tab, so every selection goes through the one change callback

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../../features/store/StoreWindow.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PillTabs`](#interface-PillTabs) | function | ×7 | ×7 | A row of rounded pill buttons choosing one of `options`. | `src/frontend/components/ui/PillTabs.tsx:50-118` |

<a id="interface-PillTabs"></a>

**`PillTabs`** · `src/frontend/components/ui/PillTabs.tsx:50-118` · function · ×7 files · ×7 uses

```tsx
export function PillTabs<T extends string>({ options, value, onChange, tabs, className, pillClassName, disabled, quiet = false }: {
  /** `ariaLabel` names an icon-only option; `onPointerDown` starts a drag of the pill, a plain click still selects it. */
  options: readonly { value: T; label: ReactNode; ariaLabel?: string; close?: { label: string; onClick: () => void }; onPointerDown?: (event: PointerEvent<HTMLElement>) => void }[]
  value: T
  onChange: (value: T) => void
  tabs?: TabSemantics
  className?: string
  /** Overrides the pill padding, e.g. `px-2` for icon pills. */
  pillClassName?: string
  disabled?: boolean
  /** Muted text and a soft fill for the selected pill, for forms where many choices sit side by side. */
  quiet?: boolean
})
```

A row of rounded pill buttons choosing one of `options`.

- With `tabs` the row is a `tablist` of focus-ringed `tab`s controlling one panel
  - Keyboard follows the WAI-ARIA tabs pattern: only the selected tab is in the Tab order (roving tabindex)
  - ArrowRight/ArrowLeft focus and select the next/previous enabled tab, wrapping at the ends; Home/End the first/last
- Without it the pills are plain buttons
- An option with `close` gets a close button right after its pill
