# `src/lib/previews/pyproject.toml`

Manifest declaring the dependencies of the package that runs previews of the app.

Consumes:
- The workspace members `gigachad-foundation`, `gigachad-storage` and `gigachad-factory-client`

Provides:
- The uv workspace member `gigachad-previews`

Facts:
- `package = false`: uv does not build or install it as a distribution
- Which imports between packages are allowed stands in the root `pyproject.toml`, not here (AGENTS.md)

## Directory

- [`src/lib/previews/`](../previews.md)
