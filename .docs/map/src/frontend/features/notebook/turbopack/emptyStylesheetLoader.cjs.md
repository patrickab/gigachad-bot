# `src/frontend/features/notebook/turbopack/emptyStylesheetLoader.cjs`

Turbopack loader that empties the Jupyter packages' stylesheets the notebook editor does not use.

Consumes:
- The Turbopack rules in `next.config.mjs`, which choose the stylesheets it applies to

Provides:
- An empty stylesheet for every file it is applied to

Facts:
- No source file imports it, the reference is in `next.config.mjs`

## Directory

- [`src/frontend/features/notebook/turbopack/`](../turbopack.md)
