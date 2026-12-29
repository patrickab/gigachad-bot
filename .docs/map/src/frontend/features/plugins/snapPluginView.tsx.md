# `src/frontend/features/plugins/snapPluginView.tsx`

Makes a project plugin's page a view that opens in a tab.

Consumes:
- The lazily loaded plugin tab, which shows the page of a plugin given its project and name

Provides:
- The `plugin` view kind: its `path` is the plugin's name, and as a tab item it keeps the project and the plugin's title

Facts:
- The page is keyed by project and name, so a view that moves to another plugin mounts anew

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/features/plugins/LazyPlugin.ts`](LazyPlugin.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pluginView`](#interface-pluginView) | constant | ×1 | ×1 | `path` is the plugin's name. | `src/frontend/features/plugins/snapPluginView.tsx:9-17` |

<a id="interface-pluginView"></a>

**`pluginView`** · `src/frontend/features/plugins/snapPluginView.tsx:9-17` · constant · ×1 files · ×1 uses

```tsx
export const pluginView
```

`path` is the plugin's name.
