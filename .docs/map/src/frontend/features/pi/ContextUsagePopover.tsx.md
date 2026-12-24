# `src/frontend/features/pi/ContextUsagePopover.tsx`

Popover on the top bar's context readout that breaks down what fills a thread's context window.

When the window's size is known, it shows the window as a bar with free space and, if the breakdown names one, the reserve kept for auto-compaction, then the prompt and conversation parts with their token counts. Prompt parts unfold to single skills, context files and tools.

Consumes:
- A context breakdown and its derived parts and bar segments from the context usage model
- Optionally the harness's own session id, shown for copying because its command line resumes by it

Provides:
- The trigger with its popover, and the breakdown view and part colours on their own

Invariants:
- What shows depends only on the fields the breakdown carries, never on which harness ran the thread
- An estimated count of a part, a tool group or a single row is marked with `~`; the screen reader label with "about" exists on parts that unfold, and the totals beside Prompt and Conversation carry no mark
- Parts without tokens are not listed

State:
- The highlighted part, shared so hovering a row or bar segment singles it out in both

Facts:
- The second bar shows the used part alone at full width, because in a large window the used share is only a sliver
- Percentages of parts are of the parts' sum, while the headline percentage is used tokens of the window
- Tools unfold by origin (built-in or MCP server) only when the breakdown lists an MCP server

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
