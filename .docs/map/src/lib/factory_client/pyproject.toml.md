# `src/lib/factory_client/pyproject.toml`

Package manifest of the backend's agent factory client, naming the packages it depends on.

Consumes:
- The workspace package foundation, plus pydantic and watchfiles

Provides:
- The uv workspace member `gigachad-factory-client`, not built as a distributable (`package = false`)

## Directory

- [`src/lib/factory_client/`](../factory_client.md)
