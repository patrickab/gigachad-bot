# `src/frontend/features/mobile/factory/FactoryHome.tsx`

The phone's factory page (`/m/factory`) of one repository: what waits for the user or the supervisor, what works, the…

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](FactoryRows.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/factory/page.tsx`](../../../app/m/factory/page.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryHome`](#interface-FactoryHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryHome.tsx:51-60` |
| [`useFactoryRepo`](#interface-useFactoryRepo) | function | ×1 | ×1 | The repository in view: the last pick on this device, else the newest session's, else the first; null until known. | `src/frontend/features/mobile/factory/FactoryHome.tsx:34-49` |

<a id="interface-FactoryHome"></a>

**`FactoryHome`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:51-60` · function · ×1 files · ×1 uses

```tsx
export function FactoryHome()
```

<a id="interface-useFactoryRepo"></a>

**`useFactoryRepo`** · `src/frontend/features/mobile/factory/FactoryHome.tsx:34-49` · function · ×1 files · ×1 uses

```tsx
export function useFactoryRepo()
```

The repository in view: the last pick on this device, else the newest session's, else the first; null until known.
