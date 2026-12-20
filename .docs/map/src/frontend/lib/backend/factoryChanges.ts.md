# `src/frontend/lib/backend/factoryChanges.ts`

The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`,…

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/urls.ts`](urls.ts.md)

## Imported by

- [`src/frontend/features/factory/useFactoryTasks.ts`](../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../../features/pi/useSessionWaves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeFactoryChanges`](#interface-observeFactoryChanges) | function | ×4 | ×4 | Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve. | `src/frontend/lib/backend/factoryChanges.ts:77-89` |

<a id="interface-observeFactoryChanges"></a>

**`observeFactoryChanges`** · `src/frontend/lib/backend/factoryChanges.ts:77-89` · function · ×4 files · ×4 uses

```ts
export function observeFactoryChanges(listener: () => void): () => void
```

Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve.
