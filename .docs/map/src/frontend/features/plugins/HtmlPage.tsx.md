# `src/frontend/features/plugins/HtmlPage.tsx`

Shows a plugin's HTML page in a sandboxed frame and lets it call that plugin's actions.

Plugins may bring a plain `page.html` instead of a React page. It runs isolated from the app, and a small script put into the frame gives it `gigachad.call` and `gigachad.onChange`, which work through messages to this component.

Consumes:
- The sandboxed frame component, which injects the script and passes its messages on
- The plugin's host, which runs actions, and its data change events

Provides:
- In the page: `gigachad.call(action, input)` answers a promise, `gigachad.onChange(listener)` runs when the plugin's data changed

Invariants:
- Only these messages connect the page to the app, and only to actions of its own plugin
- The page's script accepts messages from its parent window only
- `gigachad.call` and `gigachad.onChange` are what written plugin pages rely on

Facts:
- Change events that occur before the frame reported ready are dropped
- The page shares no code with the React plugin API: a change to one needs its counterpart in the other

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
