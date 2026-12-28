# `src/frontend/app/present/page.tsx`

The presentation window `/present`: shows a PDF's slides to the audience or in the presenter's view.
Entry: Presentation window `/present`

The Present button of the LaTeX workbench opens the presenter's window, and the presenter opens the audience's from there; both windows share a channel named in the address.

Consumes:
- The `pdf`, `role` and `channel` parameters, written by the Present button and, for the audience's window, by the presenter's

Provides:
- A window titled by its role, so the two can be told apart in the window switcher

Invariants:
- The data layer is configured at module load, before any request: this page does not pass through the main page's setup

Facts:
- The viewer loads in the browser only, because the PDF libraries cannot render on the server
- The first render shows nothing: the address is known only in the browser

## Directory

- [`src/frontend/app/present/`](../present.md)

## Imports

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/presentParams.ts`](../../features/latex/present/presentParams.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/present/page.tsx:21-34` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/present/page.tsx:21-34` · function · ×0 files · ×0 uses

```tsx
export default function PresentPage()
```
