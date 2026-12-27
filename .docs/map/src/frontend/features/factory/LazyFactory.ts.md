# `src/frontend/features/factory/LazyFactory.ts`

Loads the factory tab, the changelog and the agent window only when first shown, outside the start page's bundle

Consumes:
- The three factory screens, imported on demand

Provides:
- Client-only versions of the factory tab, a repository's changelog and the floating agent window for the app shell

Invariants:
- The app shell must import these screens through this file: a static import pulls the board, task view and dialogs into the start page's bundle

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/AgentPage.tsx`](AgentPage.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](ChangelogView.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](snapAgentView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAgentPage`](#interface-LazyAgentPage) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyChangelogView`](#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:19-22` |
| [`LazyFactorySurface`](#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |

<a id="interface-LazyAgentPage"></a>

**`LazyAgentPage`** · `src/frontend/features/factory/LazyFactory.ts:14-17` · constant · ×1 files · ×1 uses

```ts
export const LazyAgentPage
```

<a id="interface-LazyChangelogView"></a>

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:19-22` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
```

<a id="interface-LazyFactorySurface"></a>

**`LazyFactorySurface`** · `src/frontend/features/factory/LazyFactory.ts:9-12` · constant · ×1 files · ×1 uses

```ts
export const LazyFactorySurface
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's bundle.
