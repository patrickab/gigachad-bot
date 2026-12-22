# `src/frontend/features/pi/ContextUsagePopover.tsx`

The top bar's context readout as a trigger, opening what a thread's context is made of (the parts of ./contextUsage).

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
| [`ContextUsagePopover`](#interface-ContextUsagePopover) | function | ×1 | ×1 | `triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge. | `src/frontend/features/pi/ContextUsagePopover.tsx:239-263` |
| [`ContextBreakdownView`](#interface-ContextBreakdownView) | function | ×0 | ×0 | The panel's content: header, window bar, the prompt and conversation parts, free space and buffer. | `src/frontend/features/pi/ContextUsagePopover.tsx:190-226` |
| [`partColor`](#interface-partColor) | function | ×0 | ×0 |  | `src/frontend/features/pi/ContextUsagePopover.tsx:24-27` |

<a id="interface-ContextUsagePopover"></a>

**`ContextUsagePopover`** · `src/frontend/features/pi/ContextUsagePopover.tsx:239-263` · function · ×1 files · ×1 uses

```tsx
export function ContextUsagePopover({ breakdown, harnessSessionId, triggerContent, triggerLabel, triggerClassName }: {
  breakdown: ContextBreakdown
  harnessSessionId?: string | null
  triggerContent: ReactNode
  triggerLabel: string
  triggerClassName?: string
})
```

`triggerContent` (the readout) as a button opening the breakdown below it, lined up with its right edge.

<a id="interface-ContextBreakdownView"></a>

**`ContextBreakdownView`** · `src/frontend/features/pi/ContextUsagePopover.tsx:190-226` · function · ×0 files · ×0 uses

```tsx
export function ContextBreakdownView({ breakdown }: { breakdown: ContextBreakdown })
```

The panel's content: header, window bar, the prompt and conversation parts, free space and buffer.

<a id="interface-partColor"></a>

**`partColor`** · `src/frontend/features/pi/ContextUsagePopover.tsx:24-27` · function · ×0 files · ×0 uses

```tsx
export function partColor(id: ContextPartId): string
```
