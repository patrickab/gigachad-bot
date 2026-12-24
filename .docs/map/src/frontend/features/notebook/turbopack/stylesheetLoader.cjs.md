# `src/frontend/features/notebook/turbopack/stylesheetLoader.cjs`

Turbopack loader that turns a Jupyter stylesheet imported as text into a normal stylesheet of the page.

Jupyter packages import some stylesheets with `?raw`, which webpack turns into page styles. This loader gives Turbopack the same result.

Consumes:
- The Turbopack rules in `next.config.mjs`, which choose the imports it applies to

Provides:
- A module that loads the stylesheet and exports an empty string as its text

Invariants:
- The generated import names the same file without `?raw`, relative to the stylesheet's own folder

Facts:
- Code that reads the imported text gets an empty string

## Directory

- [`src/frontend/features/notebook/turbopack/`](../turbopack.md)
