# `src/lib/threads/pyproject.toml`

Manifest declaring the dependencies of the backend's agent threads package.

Consumes:
- The workspace members foundation, storage, host-files, content, model-access, factory-client and previews

Provides:
- The uv workspace member `gigachad-threads`

Facts:
- `package = false`: uv does not build or install it as a distribution
- Which imports between packages are allowed stands in the root `pyproject.toml`, not here (AGENTS.md)

## Directory

- [`src/lib/threads/`](../threads.md)
