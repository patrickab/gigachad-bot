# `src/frontend/hooks/useLoadWhile.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](../features/factory/WaveTree.tsx.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/pi/PiTab.tsx`](../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../features/settings/useModelSettings.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../features/sharing/ShareButton.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](useLoaded.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLoadWhile`](#interface-useLoadWhile) | function | ×11 | ×15 | Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its… | `src/frontend/hooks/useLoadWhile.ts:12-25` |

<a id="interface-useLoadWhile"></a>

**`useLoadWhile`** · `src/frontend/hooks/useLoadWhile.ts:12-25` · function · ×11 files · ×15 uses

```ts
export function useLoadWhile<T>(active: boolean, load: () => Promise<T>, onValue: (value: T) => void, onError?: (cause: unknown) => void): void
```

Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its failure to `onError`.

- A result arriving after `active` turned false, `load` changed or the component unmounted is dropped
- Pass a stable `load` (a module function or a `useCallback` over its inputs); `onValue` and `onError` may be inline
- Without `onError` a failure is ignored
