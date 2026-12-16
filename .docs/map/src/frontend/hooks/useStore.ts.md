# `src/frontend/hooks/useStore.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/store.ts`](../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/pi/usePiSession.ts`](../features/pi/usePiSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useStore`](#interface-useStore) | function | ×4 | ×7 | `select(value)` of `store`, re-rendering when it changes. `select` returns a primitive or a reference the value holds,… | `src/frontend/hooks/useStore.ts:7-10` |

<a id="interface-useStore"></a>

**`useStore`** · `src/frontend/hooks/useStore.ts:7-10` · function · ×4 files · ×7 uses

```ts
export function useStore<T, S = T>(store: Pick<Store<T>, "get" | "subscribe">, select: (value: T) => S = (value) => value as unknown as S): S
```

`select(value)` of `store`, re-rendering when it changes. `select` returns a primitive or a reference the value holds, never a new object.
