# `src/frontend/features/notebook/turbopack/svgMarkupLoader.cjs`

Turbopack loader that gives the Jupyter packages' scripts their svg icons as markup text.

Consumes:
- The Turbopack rules in `next.config.mjs`, which choose the svg imports it applies to

Provides:
- A module whose default export is the svg's markup string

Facts:
- JupyterLab's icon class (`LabIcon`) expects markup, not an image URL

## Directory

- [`src/frontend/features/notebook/turbopack/`](../turbopack.md)
