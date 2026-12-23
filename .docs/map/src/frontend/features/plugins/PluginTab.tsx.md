# `src/frontend/features/plugins/PluginTab.tsx`

A tab showing one plugin's page: loads it, keeps the plugin running while it is open (`watchPlugin`) and loads it again…

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/features/plugins/HtmlPage.tsx`](HtmlPage.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](hostApi.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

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
