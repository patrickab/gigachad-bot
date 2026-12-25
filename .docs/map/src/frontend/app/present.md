# `src/frontend/app/present`

The presentation window `/present`: shows a PDF slide deck to the audience or in the presenter's view.

The Present button of the LaTeX workbench (the editor for LaTeX documents) opens it as the presenter's window, and the presenter opens the audience's window from there. The address names the PDF, the role and a channel that both windows share. The page reads the address, titles the window by its role and sets up access to the backend, which it must do itself because it does not pass through the main page; the slide views come from `src/frontend/features/latex/present`.

## Boundaries

- Slide display, notes and timer belong in `src/frontend/features/latex/present`, not here
- The slide viewer loads in the browser only: the PDF libraries cannot render on the server

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`page.tsx`](present/page.tsx.md) | The presentation window `/present`: shows a PDF's slides to the audience or in the presenter's view. |

## Entry points

- [`src/frontend/app/present/page.tsx`](present/page.tsx.md) — Presentation window `/present`

## Imports from

- [`src/frontend/features/latex/present/`](../features/latex/present.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
