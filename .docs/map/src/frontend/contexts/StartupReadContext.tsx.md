# `src/frontend/contexts/StartupReadContext.tsx`

?

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/syncStream.ts`](../lib/backend/syncStream.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StartupReadProvider`](#interface-StartupReadProvider) | function | ×1 | ×2 | Surface failed startup reads without replacing or remounting the workspace. | `src/frontend/contexts/StartupReadContext.tsx:15-44` |
| [`useStartupRead`](#interface-useStartupRead) | function | ×1 | ×1 | Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable. | `src/frontend/contexts/StartupReadContext.tsx:47-109` |

<a id="interface-StartupReadProvider"></a>

**`StartupReadProvider`** · `src/frontend/contexts/StartupReadContext.tsx:15-44` · function · ×1 files · ×2 uses

```tsx
export function StartupReadProvider({ children }: { children: ReactNode })
```

Surface failed startup reads without replacing or remounting the workspace.

<a id="interface-useStartupRead"></a>

**`useStartupRead`** · `src/frontend/contexts/StartupReadContext.tsx:47-109` · function · ×1 files · ×1 uses

```tsx
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true)
```

Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable.
