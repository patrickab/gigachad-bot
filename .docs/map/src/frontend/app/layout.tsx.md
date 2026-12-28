# `src/frontend/app/layout.tsx`

The HTML shell around every page: fonts, metadata and the small scripts that must run before the app starts.
Entry: Root layout: the document every page of the frontend is rendered into

Theme and colours have to be right at the first paint, before any app code has loaded, so this layout writes inline scripts into the page head. They apply the saved theme, load the user's colour scheme from the backend, fill in a missing browser function on plain http and suppress the long-press menu on touch.

Consumes:
- The user settings cached in the browser under `user-settings`, with the older `theme` and `glass` keys as fallback
- The backend's `/theme.css`, the user's colour scheme; without one it answers 404, which is ignored
- The local backend address and loopback host names from `lib/clientSetup.ts`, written into the script at render time
- The globals the Tauri desktop app injects before any page script, for its server address
- The highlighter opacity of `lib/drawing.ts`

Provides:
- The `light` and `glass` classes on `<html>` before hydration, from the browser's cached settings: a browser without them starts dark until the settings load
- `crypto.randomUUID` on plain http, where browsers do not offer it
- The font variables the global stylesheet reads
- The `--highlight-opacity` variable on `<html>`, so highlighter ink on screen matches the exported ink

Invariants:
- Nothing here depends on the request or the platform at render time: the layout is prerendered into the static export
- The stylesheet script picks the API base by the same rules as `lib/clientSetup.ts` and the desktop platform code; a change there must be repeated here

Facts:
- The favicon is the 192 px icon of `public/icons/`
- The head scripts are strings and cannot import modules; the names of the desktop globals are written out literally in one of them
- The theme stylesheet is added with `document.write` while the head is parsed, so it blocks the first paint as a static link would
- A desktop app without a chosen server gets no theme stylesheet; the app then shows the server-address prompt
- Fonts are self-hosted so builds never fetch them; the icon font is not preloaded and loads when a page shows such a glyph

## Directory

- [`src/frontend/app/`](../app.md)

## Imports

- [`src/frontend/app/globals.css`](globals.css.md)
- [`src/frontend/lib/clientSetup.ts`](../lib/clientSetup.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/layout.tsx:125-140` |
| [`metadata`](#interface-metadata) | constant | ×0 | ×0 |  | `src/frontend/app/layout.tsx:44-53` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/layout.tsx:125-140` · function · ×0 files · ×0 uses

```tsx
export default function RootLayout({ children }: { children: React.ReactNode })
```

<a id="interface-metadata"></a>

**`metadata`** · `src/frontend/app/layout.tsx:44-53` · constant · ×0 files · ×0 uses

```tsx
export const metadata: Metadata
```
