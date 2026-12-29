# `src/frontend/hooks/useIsMounted.ts`

Tells a late asynchronous answer whether its component is still on screen.

Provides:
- A ref that is true while the component is mounted

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsMounted`](#interface-useIsMounted) | function | ×3 | ×3 |  | `src/frontend/hooks/useIsMounted.ts:4-11` |

<a id="interface-useIsMounted"></a>

**`useIsMounted`** · `src/frontend/hooks/useIsMounted.ts:4-11` · function · ×3 files · ×3 uses

```ts
export function useIsMounted(): RefObject<boolean>
```
