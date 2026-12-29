# `src/frontend/features/mobile/factory/retryCancelMenu.tsx`

The menu of a factory task or wave on the phone: a header button and its sheet, offering the retry and cancel the…

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](WaveScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRetryCancelMenu`](#interface-useRetryCancelMenu) | function | ×2 | ×2 | `error` is why the last retry or cancel was refused, "" when none. | `src/frontend/features/mobile/factory/retryCancelMenu.tsx:12-40` |

<a id="interface-useRetryCancelMenu"></a>

**`useRetryCancelMenu`** · `src/frontend/features/mobile/factory/retryCancelMenu.tsx:12-40` · function · ×2 files · ×2 uses

```tsx
export function useRetryCancelMenu({ subject, id, actions, refresh }: {
  subject: "task" | "wave"
  id: string
  /** The factory's actions its state accepts now. */
  actions: readonly string[]
  refresh: () => Promise<unknown>
}): { menu: ReactNode; error: string }
```

`error` is why the last retry or cancel was refused, "" when none.
