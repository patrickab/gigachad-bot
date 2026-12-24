# `src/frontend/features/notebook/empty.css`

Empty stylesheet that stands in for the Jupyter packages' stylesheets the notebook editor does not use.

Provides:
- A replacement target for the bundler setup in `next.config.mjs`

Invariants:
- Stays without rules: any rule here would be applied in place of each replaced library stylesheet

Facts:
- No source file imports it, the reference is in `next.config.mjs`, so it is not dead code

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)
