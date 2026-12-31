# `src/frontend/hooks/useLoadWhile.ts`

React hook that loads data each time a condition turns true and drops answers that arrive too late

Consumes:
- A load function with a stable identity
- Whether the view's reads are due: in a view held back until its first paint the load waits, also while the condition is true

Provides:
- Results arriving after deactivation, a changed load function or unmount are never delivered

Facts:
- An inline load function loads again on every render
- Without an error handler a failure is silently ignored

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/FirstPaintContext.tsx`](../contexts/FirstPaintContext.tsx.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../features/settings/useModelSettings.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../features/sharing/ShareButton.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](useLoaded.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLoadWhile`](#interface-useLoadWhile) | function | ×10 | ×13 | Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its… | `src/frontend/hooks/useLoadWhile.ts:14-28` |

<a id="interface-useLoadWhile"></a>

**`useLoadWhile`** · `src/frontend/hooks/useLoadWhile.ts:14-28` · function · ×10 files · ×13 uses

```ts
export function useLoadWhile<T>(active: boolean, load: () => Promise<T>, onValue: (value: T) => void, onError?: (cause: unknown) => void): void
```

Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its failure to `onError`.

- A result arriving after `active` turned false, `load` changed or the component unmounted is dropped
- `load` must be stable; `onValue` and `onError` may be inline
- Without `onError` a failure is ignored
