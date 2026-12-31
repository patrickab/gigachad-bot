# `src/frontend/contexts/FirstPaintContext.tsx`

Lets a view show its content before it reads what stands beside it: under `ReadsAfterFirstPaint`, reads that ask…

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](../features/pi/useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../features/pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAreReadsDue`](#interface-useAreReadsDue) | constant | ×6 | ×6 | Whether a read that waits for the first paint may start. | `src/frontend/contexts/FirstPaintContext.tsx:10` |
| [`ReadsAfterFirstPaint`](#interface-ReadsAfterFirstPaint) | function | ×1 | ×2 | Holds reads of `children` back until their first paint: those of `usePolling`, `useLoadWhile`, `useResourceOnMount` and… | `src/frontend/contexts/FirstPaintContext.tsx:17-29` |

<a id="interface-useAreReadsDue"></a>

**`useAreReadsDue`** · `src/frontend/contexts/FirstPaintContext.tsx:10` · constant · ×6 files · ×6 uses

```tsx
export const useAreReadsDue
```

Whether a read that waits for the first paint may start.

<a id="interface-ReadsAfterFirstPaint"></a>

**`ReadsAfterFirstPaint`** · `src/frontend/contexts/FirstPaintContext.tsx:17-29` · function · ×1 files · ×2 uses

```tsx
export function ReadsAfterFirstPaint({ children }: { children: ReactNode })
```

Holds reads of `children` back until their first paint: those of `usePolling`, `useLoadWhile`, `useResourceOnMount`
and any effect that asks `useAreReadsDue`. Other reads start at once, so read what that paint shows with one of those.
After a press React runs effects before the paint, so a dozen requests started in them are waited for.
