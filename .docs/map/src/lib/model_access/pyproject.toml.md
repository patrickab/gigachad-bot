# `src/lib/model_access/pyproject.toml`

Manifest declaring the dependencies of the backend's language model access package.

Consumes:
- The workspace members `gigachad-foundation` and `gigachad-storage`

Provides:
- The uv workspace member `gigachad-model-access`

Facts:
- `package = false`: uv does not build or install it as a distribution
- Which imports between packages are allowed stands in the root `pyproject.toml`, not here (AGENTS.md)

## Directory

- [`src/lib/model_access/`](../model_access.md)
