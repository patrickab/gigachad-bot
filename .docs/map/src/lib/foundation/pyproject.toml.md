# `src/lib/foundation/pyproject.toml`

Package manifest of the backend's shared low-level helpers.

Consumes:
- Only the third-party packages httpx, orjson and pydantic, no other workspace package

Provides:
- The uv workspace member `gigachad-foundation`, not built as a distributable (`package = false`)

## Directory

- [`src/lib/foundation/`](../foundation.md)
