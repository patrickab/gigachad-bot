# `src/frontend/features/pi/useThreadContextBreakdown.ts`

Loads what fills an agent thread's context window, for the popover in the top bar.

The top bar shows how full the model's context is; its popover breaks that total down. The breakdown is read again after every finished turn.

Consumes:
- The backend's context breakdown of a thread
- The harness capability `contextUsage`: without it nothing is requested
- The live thread's revision, which rises on each load and each ended turn
- Whether the view's reads are due: in a view held back until its first paint the read waits

Provides:
- The breakdown, or null until read, after a failed read and for harnesses that cannot tell; the top bar then shows the total alone

Facts:
- The previous breakdown stays shown while a new read runs
- Nothing is read before the thread is loaded (revision 0)

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/contexts/FirstPaintContext.tsx`](../../contexts/FirstPaintContext.tsx.md)
- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadContextBreakdown`](#interface-useThreadContextBreakdown) | function | ×1 | ×1 | Null until read, after a failed read, and for a harness without `contextUsage`; the last read stays while the next runs. | `src/frontend/features/pi/useThreadContextBreakdown.ts:11-33` |

<a id="interface-useThreadContextBreakdown"></a>

**`useThreadContextBreakdown`** · `src/frontend/features/pi/useThreadContextBreakdown.ts:11-33` · function · ×1 files · ×1 uses

```ts
export function useThreadContextBreakdown(threadId: string): ContextBreakdown | null
```

Null until read, after a failed read, and for a harness without `contextUsage`; the last read stays while the next runs.
