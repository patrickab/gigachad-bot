# `src/frontend/features/pi/useThreadContextBreakdown.ts`

The context-usage breakdown of one thread (contract thread-tab-parts), for the top bar's context popover.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadContextBreakdown`](#interface-useThreadContextBreakdown) | function | ×1 | ×1 | Hold `threadId` live while mounted and answer its Pi context breakdown; null before the summary is read or for another… | `src/frontend/features/pi/useThreadContextBreakdown.ts:11-16` |

<a id="interface-useThreadContextBreakdown"></a>

**`useThreadContextBreakdown`** · `src/frontend/features/pi/useThreadContextBreakdown.ts:11-16` · function · ×1 files · ×1 uses

```ts
export function useThreadContextBreakdown(threadId: string): ContextBreakdown | null
```

Hold `threadId` live while mounted and answer its Pi context breakdown; null before the summary is read or for another harness.
