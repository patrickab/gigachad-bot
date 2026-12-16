# `learnharness-overlay/overrides/components/top-bar.tsx`

?

## Directory

- [`learnharness-overlay/overrides/components/`](../components.md)

## Imports

- [`learnharness-overlay/embed/chrome.tsx`](../../embed/chrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TopBar`](#interface-TopBar) | function | ×0 | ×0 | Upstream's top bar inside a `data-cf-top-bar` marker (`display: contents`). The session's title bar (title, rename,… | `learnharness-overlay/overrides/components/top-bar.tsx:16-24` |

<a id="interface-TopBar"></a>

**`TopBar`** · `learnharness-overlay/overrides/components/top-bar.tsx:16-24` · function · ×0 files · ×0 uses

```tsx
export function TopBar(props: ComponentProps<typeof UpstreamTopBar>)
```

Upstream's top bar inside a `data-cf-top-bar` marker (`display: contents`). The session's title bar (title, rename,
Plan chip, coverage ring, phase chip) is marked `data-cf-session-title` by its content (`embed/chrome.tsx`
`useSessionTitleBar`): hidden in drive mode by `theme/chrome.css`, still mounted. The shell shows its title and chips
(`session-meta`) and opens its Plan popup through it (`open-panel`). Other bars (the chain table's search and close)
stay visible.
