# `src/frontend/features/pi/ContextUsagePopover.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextUsagePopover`](#interface-ContextUsagePopover) | function | ×1 | ×1 | `triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge. | `src/frontend/features/pi/ContextUsagePopover.tsx:215-237` |
| [`ContextBreakdownView`](#interface-ContextBreakdownView) | function | ×0 | ×0 | The panel's content: header, window bar, the prompt and conversation parts, free space and buffer. | `src/frontend/features/pi/ContextUsagePopover.tsx:170-212` |
| [`categoryColor`](#interface-categoryColor) | function | ×0 | ×0 |  | `src/frontend/features/pi/ContextUsagePopover.tsx:21-24` |

<a id="interface-ContextUsagePopover"></a>

**`ContextUsagePopover`** · `src/frontend/features/pi/ContextUsagePopover.tsx:215-237` · function · ×1 files · ×1 uses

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

**`ContextBreakdownView`** · `src/frontend/features/pi/ContextUsagePopover.tsx:170-212` · function · ×0 files · ×0 uses

```tsx
export function ContextBreakdownView({ breakdown }: { breakdown: ContextBreakdown })
```

The panel's content: header, window bar, the prompt and conversation parts, free space and buffer.

<a id="interface-categoryColor"></a>

**`categoryColor`** · `src/frontend/features/pi/ContextUsagePopover.tsx:21-24` · function · ×0 files · ×0 uses

```tsx
export function categoryColor(id: ContextCategoryId): string
```
