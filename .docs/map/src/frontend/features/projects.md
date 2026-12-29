# `src/frontend/features/projects`

A project's kanban board in a floating window, with cards in Backlog, Doing and Done.

The app shell opens the board on demand, and the backend stores its cards. A project that cannot be loaded shows the reason with a retry in the board's window. A move shows at once; when the backend refuses it, the card goes back and the reason shows on the board until a move started after the refusal succeeds. A deleted card is only hidden until the app-wide undo period ends.

## Boundaries

- The app shell reaches the board only through its on-demand loader: a static import puts it into the start page's bundle
- Whoever shows the board must remount it per project through its `key`: otherwise a late answer lands on another project's board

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
| [`LazyProjectDashboard`](projects/LazyProjectDashboard.ts.md#interface-LazyProjectDashboard) | constant | ×1 | ×1 |  | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |

**`LazyProjectDashboard`** · `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyProjectDashboard
```
