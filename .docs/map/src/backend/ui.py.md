# `src/backend/ui.py`

Serves the built web app's static files from the backend's own address and sets how long browsers keep them.

Production has no separate web server: the backend mounts this last, so every API route wins. It serves the build that the deploy script switches in, without a restart.

Consumes:
- The build folders in `ui/` of the state folder, `current` linking to the served one, written by `redeploy.sh`
- Starlette's StaticFiles, which answers ETag, 304 and byte ranges

Provides:
- Pages also under their names without `.html`
- `Cache-Control`: a year and immutable for found files under `_next/static/`, `no-cache` for everything else
- A hashed file missing from the current build is served from a kept former build

Invariants:
- A missing file is never marked immutable, since a later deploy may bring it back
- Unknown `api/` paths answer a JSON 404, not the UI's 404 page

Facts:
- The former-build fallback covers only `_next/static/`; other files and pages come from the current build alone
- No file is compressed here, and TransferMiddleware passes these answers since their ETags are strong
- The ETag is Starlette's hash of modification time and size, so a byte-identical file of a new build gets a new ETag and is sent again in full

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/config.py`](../config.py.md)

## Imported by

- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UiFiles`](#interface-UiFiles) | class | ×1 | ×1 |  | `src/backend/ui.py:23-53` |

<a id="interface-UiFiles"></a>

**`UiFiles`** · `src/backend/ui.py:23-53` · class · ×1 files · ×1 uses

```python
class UiFiles(StaticFiles)
```
