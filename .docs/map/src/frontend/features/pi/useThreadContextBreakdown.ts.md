# `src/frontend/features/pi/useThreadContextBreakdown.ts`

The context breakdown of one thread, for the top bar's context popover (contract thread-features-seams).

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/contextUsage.ts`](contextUsage.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadContextBreakdown`](#interface-useThreadContextBreakdown) | function | ×1 | ×1 | Hold `threadId` live while mounted and answer its context breakdown; null until read, or for a harness without… | `src/frontend/features/pi/useThreadContextBreakdown.ts:14-35` |

<a id="interface-useThreadContextBreakdown"></a>

**`useThreadContextBreakdown`** · `src/frontend/features/pi/useThreadContextBreakdown.ts:14-35` · function · ×1 files · ×1 uses

```ts
export function useThreadContextBreakdown(threadId: string): ContextBreakdown | null
```

Hold `threadId` live while mounted and answer its context breakdown; null until read, or for a harness without `contextUsage`.
