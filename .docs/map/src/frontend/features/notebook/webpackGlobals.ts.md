# `src/frontend/features/notebook/webpackGlobals.ts`

Declares a webpack global that the notebook library assigns, so it also loads under Turbopack.

Consumes:
- `NEXT_PUBLIC_BASE_PATH`, for the public path of the app's bundles

Provides:
- A defined `__webpack_public_path__` on the global scope, an existing value is kept

Invariants:
- Imported before `@datalayer/jupyter-react`

Facts:
- Without it the library's assignment to an undeclared variable throws, since modules run in strict mode

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
