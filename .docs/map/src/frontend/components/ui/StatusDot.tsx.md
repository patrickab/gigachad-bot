# `src/frontend/components/ui/StatusDot.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../features/factory/states.ts.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](../../features/pi/BrainstormCards.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../../features/pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StatusDot`](#interface-StatusDot) | function | ×8 | ×11 | Small state dot: faint when nothing runs, pulsing while something works, solid ink when it waits on the user, danger on… | `src/frontend/components/ui/StatusDot.tsx:24-26` |
| [`StatusTone`](#interface-StatusTone) | type | ×6 | ×10 |  | `src/frontend/components/ui/StatusDot.tsx:3` |

<a id="interface-StatusDot"></a>

**`StatusDot`** · `src/frontend/components/ui/StatusDot.tsx:24-26` · function · ×8 files · ×11 uses

```tsx
export function StatusDot({ tone, hollow = false }: { tone: StatusTone; hollow?: boolean })
```

Small state dot: faint when nothing runs, pulsing while something works, solid ink when it waits on the user, danger on failure. `hollow` draws only its ring.

<a id="interface-StatusTone"></a>

**`StatusTone`** · `src/frontend/components/ui/StatusDot.tsx:3` · type · ×6 files · ×10 uses

```tsx
export type StatusTone
```
