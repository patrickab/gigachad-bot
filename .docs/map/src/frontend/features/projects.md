# `src/frontend/features/projects`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                             | Description |
| ---------------------------------------------------------------- | --- |
| [`LazyProjectDashboard.ts`](projects/LazyProjectDashboard.ts.md) | Loads the project board only when it is first opened, to keep it out of the start page's bundle. |
| [`ProjectDashboard.tsx`](projects/ProjectDashboard.tsx.md)       | A project's kanban board in a floating window: add, move and delete cards in Backlog, Doing and Done. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyProjectDashboard`](projects/LazyProjectDashboard.ts.md#interface-LazyProjectDashboard) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start… | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |

**`LazyProjectDashboard`** · `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyProjectDashboard
```

Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start page's bundle.
