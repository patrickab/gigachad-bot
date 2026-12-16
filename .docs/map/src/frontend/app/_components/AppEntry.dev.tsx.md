# `src/frontend/app/_components/AppEntry.dev.tsx`

?

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/App.tsx`](App.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppEntry`](#interface-AppEntry) | constant | ×0 | ×0 | The app under `next dev`: rendered in the browser only. | `src/frontend/app/_components/AppEntry.dev.tsx:12` |

<a id="interface-AppEntry"></a>

**`AppEntry`** · `src/frontend/app/_components/AppEntry.dev.tsx:12` · constant · ×0 files · ×0 uses

```tsx
export const AppEntry
```

The app under `next dev`: rendered in the browser only.

- The dev server compiles the app once, for the browser, not a second time for a server render: less work on every
  edit, less memory
- A build never loads this file: the page it prerenders is checked by `next build`
