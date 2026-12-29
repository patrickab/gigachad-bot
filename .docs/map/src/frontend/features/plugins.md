# `src/frontend/features/plugins`

Shows a project's plugins, small apps with a page and backend actions of their own, each in a tab of the app.

Plugins are often written while they are shown, so an open tab keeps its plugin running, reloads the page when its files change and contains errors in it. The tab asks the backend for the page and gets either React code, compiled there and run inside the app with the app's full rights, or plain HTML, run in a sandboxed frame that reaches the app only through messages. Both kinds can call their own plugin's backend actions. When the plugin's data changed, an HTML page is told, while for a React page the app reads the action results it shows again. A page that fails to load is replaced by the error with a retry, and every load starts without the old page's state.

## Boundaries

- What pages can import from the module `gigachad`, and `gigachad.call` and `gigachad.onChange` in HTML pages, is a contract with every written plugin: add, never rename
- The app shell reaches the plugin tab only through its on-demand loader: a static import puts plugin code into the start page's bundle

## Where to change

- Offer plugin pages a new app function or component (what React pages and HTML pages are given is written separately, so each needs its own part): `src/frontend/features/plugins/HtmlPage.tsx`, `src/frontend/features/plugins/hostApi.ts`
- Change live reload or how a broken plugin is shown: `src/frontend/features/plugins/PluginTab.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`HtmlPage.tsx`](plugins/HtmlPage.tsx.md)             | Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions. |
| [`LazyPlugin.ts`](plugins/LazyPlugin.ts.md)           | Loads the plugin tab only when one is first opened, so its code is not in the start page's bundle. |
| [`PluginTab.tsx`](plugins/PluginTab.tsx.md)           | The tab that shows a plugin's page, keeps the plugin running while open and reloads it when its files change. |
| [`hostApi.ts`](plugins/hostApi.ts.md)                 | Defines what a plugin's React page can import from the app, and runs the page's compiled code. |
| [`snapPluginView.tsx`](plugins/snapPluginView.tsx.md) | Makes a project plugin's page a view that opens in a tab. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPluginTab`](plugins/LazyPlugin.ts.md#interface-LazyPluginTab) | constant | ×1 | ×1 |  | `src/frontend/features/plugins/LazyPlugin.ts:6-9` |
| [`pluginView`](plugins/snapPluginView.tsx.md#interface-pluginView) | constant | ×1 | ×1 | `path` is the plugin's name. | `src/frontend/features/plugins/snapPluginView.tsx:9-17` |

**`LazyPluginTab`** · `src/frontend/features/plugins/LazyPlugin.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPluginTab
```

**`pluginView`** · `src/frontend/features/plugins/snapPluginView.tsx:9-17` · constant · ×1 files · ×1 uses

```tsx
export const pluginView
```

`path` is the plugin's name.
