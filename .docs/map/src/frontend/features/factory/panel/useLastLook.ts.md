# `src/frontend/features/factory/panel/useLastLook.ts`

When the owner last looked at a factory list, so that it can tell what landed since. Kept per device.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLastLook`](#interface-useLastLook) | function | ×1 | ×1 | Until when `list` was seen before this look at it, in ms since the epoch. `newestLandingMs`: of what it shows now, null… | `src/frontend/features/factory/panel/useLastLook.ts:36-57` |

<a id="interface-useLastLook"></a>

**`useLastLook`** · `src/frontend/features/factory/panel/useLastLook.ts:36-57` · function · ×1 files · ×1 uses

```ts
export function useLastLook(list: string, isShown: boolean, newestLandingMs: number | null): number
```

Until when `list` was seen before this look at it, in ms since the epoch. `newestLandingMs`: of what it shows now, null for none.
