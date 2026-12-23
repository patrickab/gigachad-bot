# `src/frontend/features/plugins/HtmlPage.tsx`

A plugin's `page.html` in the sandboxed frame, with the bridge that lets it call the plugin's actions.

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](hostApi.ts.md)

## Imported by

- [`src/frontend/features/plugins/PluginTab.tsx`](PluginTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HtmlPage`](#interface-HtmlPage) | function | ×1 | ×1 |  | `src/frontend/features/plugins/HtmlPage.tsx:37-57` |

<a id="interface-HtmlPage"></a>

**`HtmlPage`** · `src/frontend/features/plugins/HtmlPage.tsx:37-57` · function · ×1 files · ×1 uses

```tsx
export function HtmlPage({ html, title, host, onChanged }: {
  html: string
  title: string
  host: PluginHost
  /** Subscribe to the plugin's data changes. */
  onChanged: (listener: () => void) => () => void
})
```
