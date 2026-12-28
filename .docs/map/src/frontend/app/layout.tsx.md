# `src/frontend/app/layout.tsx`

The HTML shell around every page: fonts, metadata and the small scripts that must run before the app starts.
Entry: Root layout: the document every page of the frontend is rendered into

Theme and colours have to be right at the first paint, before any app code has loaded, so this layout writes inline scripts into the page head. They apply the saved theme, load the user's colour scheme from the backend, fill in a missing browser function on plain http and suppress the long-press menu on touch.

Consumes:
- The script that shows the stored theme, from `lib/theme/startupTheme.ts`
- The script that loads the backend's colour scheme stylesheet, from `lib/clientSetup.ts`
- The self-hosted font files and the favicon

Provides:
- The stored theme, glass mode and custom theme on `<html>` before hydration; a browser with nothing stored starts dark
- The user's colour scheme blocking the first paint, where the backend has one
- `crypto.randomUUID` on plain http, where browsers do not offer it
- The font variables the global stylesheet reads

Invariants:
- Nothing here depends on the request or the platform at render time: the layout is prerendered into the static export
- The head scripts run before any module, so each must be self-contained source text

Facts:
- The favicon is the 192 px icon of `public/icons/`
- Fonts are self-hosted so builds never fetch them; the icon font is not preloaded and loads when a page shows such a glyph

## Directory

- [`src/frontend/app/`](../app.md)

## Imports

- [`src/frontend/app/globals.css`](globals.css.md)
- [`src/frontend/lib/clientSetup.ts`](../lib/clientSetup.ts.md)
- [`src/frontend/lib/drawing.ts`](../lib/drawing.ts.md)
- [`src/frontend/lib/paths.ts`](../lib/paths.ts.md)
- [`src/frontend/lib/theme/startupTheme.ts`](../lib/theme/startupTheme.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/layout.tsx:82-97` |
| [`metadata`](#interface-metadata) | constant | ×0 | ×0 |  | `src/frontend/app/layout.tsx:44-53` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/layout.tsx:82-97` · function · ×0 files · ×0 uses

```tsx
export default function RootLayout({ children }: { children: React.ReactNode })
```

<a id="interface-metadata"></a>

**`metadata`** · `src/frontend/app/layout.tsx:44-53` · constant · ×0 files · ×0 uses

```tsx
export const metadata: Metadata
```
