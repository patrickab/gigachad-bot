# `src/frontend/features/plugins/LazyPlugin.ts`

Loads the plugin tab only when one is first opened, so its code is not in the start page's bundle.

Consumes:
- The plugin tab component, imported on demand

Provides:
- The plugin tab for the app shell, rendered in the browser only

Facts:
- A static import of the plugin tab elsewhere in the shell would undo the bundle split

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/features/plugins/PluginTab.tsx`](PluginTab.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](snapPluginView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPluginTab`](#interface-LazyPluginTab) | constant | ×2 | ×2 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |

<a id="interface-LazyPluginTab"></a>

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyPluginTab
```
