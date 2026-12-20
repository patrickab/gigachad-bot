# `src/frontend/features/pi/ContextUsagePopover.tsx`

The top bar's context readout as a trigger, opening what a Pi session's context is made of (the breakdown of…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextUsagePopover`](#interface-ContextUsagePopover) | function | ×1 | ×1 | `triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge. | `src/frontend/features/pi/ContextUsagePopover.tsx:298-320` |
| [`ContextBreakdownView`](#interface-ContextBreakdownView) | function | ×0 | ×0 |  | `src/frontend/features/pi/ContextUsagePopover.tsx:245-295` |
| [`categoryColor`](#interface-categoryColor) | function | ×0 | ×0 |  | `src/frontend/features/pi/ContextUsagePopover.tsx:22-25` |

<a id="interface-ContextUsagePopover"></a>

**`ContextUsagePopover`** · `src/frontend/features/pi/ContextUsagePopover.tsx:298-320` · function · ×1 files · ×1 uses

```tsx
export function ContextUsagePopover({ breakdown, triggerContent, triggerLabel, triggerClassName }: {
  breakdown: ContextBreakdown
  triggerContent: ReactNode
  triggerLabel: string
  triggerClassName?: string
})
```

`triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge.

<a id="interface-ContextBreakdownView"></a>

**`ContextBreakdownView`** · `src/frontend/features/pi/ContextUsagePopover.tsx:245-295` · function · ×0 files · ×0 uses

```tsx
export function ContextBreakdownView({ breakdown }: { breakdown: ContextBreakdown })
```

<a id="interface-categoryColor"></a>

**`categoryColor`** · `src/frontend/features/pi/ContextUsagePopover.tsx:22-25` · function · ×0 files · ×0 uses

```tsx
export function categoryColor(id: ContextCategoryId): string
```
