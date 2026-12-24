# `src/frontend/features/notebook/turbopack`

Build-time loaders that let Turbopack bundle the Jupyter packages' stylesheets and icons for the notebook editor.

Turbopack is the bundler these loaders plug into. The Jupyter packages import some stylesheets as raw text and their svg icons as markup, and they bring stylesheets the notebook editor does not use. The loaders turn the first into normal page styles, as webpack does, hand the icons over as markup text, and empty the unused stylesheets. No source file imports them: the Turbopack rules in `next.config.mjs` decide which imports each one applies to.

## Boundaries

- Used only through the Turbopack rules in `next.config.mjs`, so a search for imports finds no user; renaming a file here means changing those rules

## Parent

- [`src/frontend/features/notebook/`](../notebook.md)

## Contents

| Name                                                                  | Description |
| --------------------------------------------------------------------- | --- |
| [`emptyStylesheetLoader.cjs`](turbopack/emptyStylesheetLoader.cjs.md) | Turbopack loader that empties the Jupyter packages' stylesheets the notebook editor does not use. |
| [`stylesheetLoader.cjs`](turbopack/stylesheetLoader.cjs.md)           | Turbopack loader that turns a Jupyter stylesheet imported as text into a normal stylesheet of the page. |
| [`svgMarkupLoader.cjs`](turbopack/svgMarkupLoader.cjs.md)             | Turbopack loader that gives the Jupyter packages' scripts their svg icons as markup text. |
