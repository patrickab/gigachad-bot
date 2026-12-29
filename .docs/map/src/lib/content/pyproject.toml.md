# `src/lib/content/pyproject.toml`

Package manifest of the backend's content library, naming the packages it depends on.

Consumes:
- The workspace packages foundation, storage and host-files, plus httpx, psycopg and pydantic

Provides:
- The uv workspace member `gigachad-content`, not built as a distributable (`package = false`)

## Directory

- [`src/lib/content/`](../content.md)
