# `src/lib/storage/pyproject.toml`

Manifest declaring the dependencies of the backend's data storage package.

Consumes:
- The workspace member `gigachad-foundation`, psycopg with its pool and pydantic

Provides:
- The uv workspace member `gigachad-storage`

Facts:
- `package = false`: uv does not build or install it as a distribution
- Which imports between packages are allowed stands in the root `pyproject.toml`, not here (AGENTS.md)

## Directory

- [`src/lib/storage/`](../storage.md)
