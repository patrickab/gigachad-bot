# `src/frontend/features/plugins`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`HtmlPage.tsx`](plugins/HtmlPage.tsx.md)   | Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions. |
| [`LazyPlugin.ts`](plugins/LazyPlugin.ts.md) | Loads the plugin tab only when one is first opened, so no plugin code is in the start page's bundle. |
| [`PluginTab.tsx`](plugins/PluginTab.tsx.md) | The tab that shows a plugin's page, keeps the plugin running while open and reloads it when its files change. |
| [`hostApi.ts`](plugins/hostApi.ts.md)       | Defines what a plugin's React page can import from the app, and runs the page's compiled code. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPluginTab`](plugins/LazyPlugin.ts.md#interface-LazyPluginTab) | constant | ×1 | ×1 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPluginTab
```
