# `src/frontend/package.json`

Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands.
Entry: The web frontend's commands: dev server, static build, lint, tests, API type generation

Consumes:
- The Python backend and the repository's `.venv` (or the interpreter in `PYTHON`), from which the API types are generated
- A GitHub release of the `jupyter-ui` fork, for the notebook library

Provides:
- The development server and the static build; the `dev` script names no port
- The command that regenerates the TypeScript API types from the backend's schema

Invariants:
- The `@jupyter/web-components` and `@jupyter/react-components` overrides stay at `^0.17.1`; without them the page freezes
- React and React DOM carry the same exact version

Facts:
- The build script is `next build` alone and downloads nothing: the ambient video is committed under `public/ambient/`
- `@datalayer/jupyter-react` is installed from a release archive of the project's own fork, not from the npm registry
- `json5` is used by the alias in `next.config.mjs`, for the Jupyter packages

## Directory

- [`src/frontend/`](../frontend.md)
