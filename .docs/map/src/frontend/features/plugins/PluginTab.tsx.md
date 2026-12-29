# `src/frontend/features/plugins/PluginTab.tsx`

The tab that shows a plugin's page, keeps the plugin running while open and reloads it when its files change.

Plugins are small apps inside a project, often being written while they are shown. The tab loads the page from the backend, runs a React page in the app or an HTML page in a sandboxed frame, and shows errors from loading a page or rendering a React page in its place.

Consumes:
- The plugin's page from the backend: HTML, or compiled React code
- The plugin's watch stream, which keeps the plugin running and reports `reload` or a data change

Provides:
- Live reload for plugin authors, and a refresh of the shown data on a change
- The error text with a retry when the page does not load, an error boundary when a React page breaks while rendering

Invariants:
- A failed reload replaces the old page with the error: the author must see that the edit is broken
- Each load gets a new host and a new key, so component state and action results of the old page do not survive a reload

Facts:
- Errors the page's code throws while being loaded are shown the same way as a failed request

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/features/plugins/HtmlPage.tsx`](HtmlPage.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](hostApi.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/plugins/LazyPlugin.ts`](LazyPlugin.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginTab`](#interface-PluginTab) | function | ×0 | ×0 |  | `src/frontend/features/plugins/PluginTab.tsx:15-59` |

<a id="interface-PluginTab"></a>

**`PluginTab`** · `src/frontend/features/plugins/PluginTab.tsx:15-59` · function · ×0 files · ×0 uses

```tsx
export function PluginTab({ slug, name, title }: { slug: string; name: string; title: string })
```
