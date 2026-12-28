# `src/frontend/features/factory/snapAgentView.tsx`

A factory agent (coder, orchestrator, reviewer, architect, scout, ...) as a page beside the tab in front.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/features/factory/LazyFactory.ts`](LazyFactory.ts.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](panel/agentWindow.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openAgent`](#interface-openAgent) | function | ×2 | ×2 | Shows the agent `handle` beside the tab in front. | `src/frontend/features/factory/snapAgentView.tsx:27-29` |
| [`agentView`](#interface-agentView) | constant | ×0 | ×0 | The view's `path` is the agent's handle `&lt;role>:&lt;id>`. | `src/frontend/features/factory/snapAgentView.tsx:17-24` |

<a id="interface-openAgent"></a>

**`openAgent`** · `src/frontend/features/factory/snapAgentView.tsx:27-29` · function · ×2 files · ×2 uses

```tsx
export function openAgent(handle: string)
```

Shows the agent `handle` beside the tab in front.

<a id="interface-agentView"></a>

**`agentView`** · `src/frontend/features/factory/snapAgentView.tsx:17-24` · constant · ×0 files · ×0 uses

```tsx
export const agentView
```

The view's `path` is the agent's handle `<role>:<id>`.
