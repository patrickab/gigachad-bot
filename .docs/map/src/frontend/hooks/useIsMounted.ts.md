# `src/frontend/hooks/useIsMounted.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsMounted`](#interface-useIsMounted) | function | ×3 | ×3 | Whether the component is still there, for what an answer that comes later may touch. | `src/frontend/hooks/useIsMounted.ts:4-11` |

<a id="interface-useIsMounted"></a>

**`useIsMounted`** · `src/frontend/hooks/useIsMounted.ts:4-11` · function · ×3 files · ×3 uses

```ts
export function useIsMounted(): RefObject<boolean>
```

Whether the component is still there, for what an answer that comes later may touch.
