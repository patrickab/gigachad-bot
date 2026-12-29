# `src/frontend/features/plugins/HtmlPage.tsx`

Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions.

Plugins may bring a plain `page.html` instead of a React page. It runs isolated from the app, and a small script put into the frame gives it `gigachad.call` and `gigachad.onChange`, which work through messages to this component.

Consumes:
- The sandboxed frame component, which injects the script and passes its messages on
- The plugin's host, which runs actions, and its data change events

Provides:
- In the page: `gigachad.call(action, input)` answers a promise, `gigachad.onChange(listener)` runs when the plugin's data changed

Invariants:
- The bridge lets the page call only actions of its own plugin; beside it the frame posts the page's height and script errors to the app
- The page's script accepts messages from its parent window only
- `gigachad.call` and `gigachad.onChange` are what written plugin pages rely on

Facts:
- Change events that occur before the frame reported ready are dropped
- The page's `gigachad` object is written apart from the React module of that name, though both run actions through the plugin's host: what is added to one is missing in the other until added there too

## Directory

- [`src/frontend/features/plugins/`](../plugins.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](hostApi.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/plugins/PluginTab.tsx`](PluginTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HtmlPage`](#interface-HtmlPage) | function | ×1 | ×1 |  | `src/frontend/features/plugins/HtmlPage.tsx:37-56` |

<a id="interface-HtmlPage"></a>

**`HtmlPage`** · `src/frontend/features/plugins/HtmlPage.tsx:37-56` · function · ×1 files · ×1 uses

```tsx
export function HtmlPage({ html, title, host, subscribeToDataChanges }: {
  html: string
  title: string
  host: PluginHost
  subscribeToDataChanges: (listener: () => void) => () => void
})
```
