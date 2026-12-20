# `src/frontend/lib/store.ts`

One value with listeners: `set` replaces it and calls every subscriber before it returns.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/chat/chatStore.ts`](../features/chat/chatStore.ts.md)
- [`src/frontend/features/threads/liveThread.ts`](../features/threads/liveThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/hooks/useStore.ts`](../hooks/useStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Store`](#interface-Store) | interface | ×4 | ×4 | One value with listeners: `set` replaces it and calls every subscriber before it returns. | `src/frontend/lib/store.ts:2-6` |
| [`createStore`](#interface-createStore) | function | ×3 | ×3 |  | `src/frontend/lib/store.ts:8-22` |

<a id="interface-Store"></a>

**`Store`** · `src/frontend/lib/store.ts:2-6` · interface · ×4 files · ×4 uses

```ts
export interface Store<T>
```

One value with listeners: `set` replaces it and calls every subscriber before it returns.

<a id="interface-createStore"></a>

**`createStore`** · `src/frontend/lib/store.ts:8-22` · function · ×3 files · ×3 uses

```ts
export function createStore<T>(initial: T): Store<T>
```
