# `src/frontend/features/notebook/turbopack`

Build-time loaders that let Turbopack bundle the Jupyter packages' stylesheets and icons for the notebook editor.

Turbopack is the bundler that builds the web frontend, and a loader rewrites a file while it is being bundled. The Jupyter packages import some stylesheets as raw text but expect them to become page styles, their scripts expect svg icons as markup instead of an image address, and they bring stylesheets the notebook editor does not use. Each loader handles one of these cases: it loads the stylesheet as a page style, hands over the icon's markup, or empties the unused stylesheet.

## Boundaries

- Used only through the Turbopack rules in `next.config.mjs`, which decide the imports each loader applies to: a search for imports finds no user, and renaming a file here means changing those rules

## Parent

- [`src/frontend/features/notebook/`](../notebook.md)

## Contents

| Name                                                                  | Description |
| --------------------------------------------------------------------- | --- |
| [`emptyStylesheetLoader.cjs`](turbopack/emptyStylesheetLoader.cjs.md) | Turbopack loader that empties the Jupyter packages' stylesheets the notebook editor does not use. |
| [`stylesheetLoader.cjs`](turbopack/stylesheetLoader.cjs.md)           | Turbopack loader that turns a Jupyter stylesheet imported as text into a normal stylesheet of the page. |
| [`svgMarkupLoader.cjs`](turbopack/svgMarkupLoader.cjs.md)             | Turbopack loader that gives the Jupyter packages' scripts their svg icons as markup text. |
