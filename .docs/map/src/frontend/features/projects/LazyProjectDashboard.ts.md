# `src/frontend/features/projects/LazyProjectDashboard.ts`

Loads the project board only when it is first opened, to keep it out of the start page's bundle.

Consumes:
- The project board component, imported on demand

Provides:
- The project board for the app shell, rendered in the browser only

Facts:
- It is a module of its own because a static import of the board would put it in the start page's bundle

## Directory

- [`src/frontend/features/projects/`](../projects.md)

## Imports

- [`src/frontend/features/projects/ProjectDashboard.tsx`](ProjectDashboard.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyProjectDashboard`](#interface-LazyProjectDashboard) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start… | `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` |

<a id="interface-LazyProjectDashboard"></a>

**`LazyProjectDashboard`** · `src/frontend/features/projects/LazyProjectDashboard.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyProjectDashboard
```

Own module, like LazyAnnotatedPdfViewer: the dashboard opens on demand, a static import would put it in the start page's bundle.
