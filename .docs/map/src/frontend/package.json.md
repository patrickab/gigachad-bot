# `src/frontend/package.json`

Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands.
Entry: The web frontend's commands: dev server, static build, lint, tests, API type generation

Consumes:
- The Python backend and the repository's `.venv`, from which the API types are generated
- GitHub releases, for the ambient video a build downloads and the notebook library

Provides:
- The development server and the static build; the `dev` script names no port, run-frontend.sh passes it
- The command that regenerates the TypeScript API types from the backend's schema

Invariants:
- The `@jupyter/web-components` and `@jupyter/react-components` overrides stay at `^0.17.1`; without them the page freezes
- React and React DOM carry the same exact version

Facts:
- A build needs network access: it downloads the ambient video on every run and stops when that fails
- `@datalayer/jupyter-react` is installed from a release archive of the project's own fork, not from the npm registry
- `json5` is imported by no app file: only the alias in `next.config.mjs` uses it, for the Jupyter packages

## Directory

- [`src/frontend/`](../frontend.md)
