# `src/backend/ui.py`

Serves the built web app's static files from the backend's own address and sets how long browsers keep them.

Production has no separate web server: the backend mounts this last, so every API route wins. It serves the build that the deploy script switches in, without a restart.

Consumes:
- The build folders in `ui/` of the state folder, `current` linking to the served one, written by `redeploy.sh`
- The `.br` and `.gz` copies `scripts/compress_ui.py` leaves beside files
- Starlette's StaticFiles, which answers ETag, 304 and byte ranges

Provides:
- Pages also under their names without `.html`
- A compressed copy instead of the file to a browser that accepts its encoding
- `Cache-Control`: a year and immutable for found files under `_next/static/`, `no-cache` for everything else
- A hashed file missing from the current build is served from a kept former build

Invariants:
- A missing file is never marked immutable, since a later deploy may bring it back
- Unknown `api/` paths answer a JSON 404, not the UI's 404 page
- A request with a Range header gets the uncompressed file, whose bytes the range counts

Facts:
- The former-build fallback covers only `_next/static/`; other files and pages come from the current build alone
- A build without compressed copies is served as it is

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/http_plumbing.py`](http_plumbing.py.md)
- [`src/config.py`](../config.py.md)

## Imported by

- [`perf/bench/static_builds.py`](../../perf/bench/static_builds.py.md)
- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UiFiles`](#interface-UiFiles) | class | ×2 | ×2 | The current build. Pages still open on a former build get its files while that build is kept. | `src/backend/ui.py:24-78` |

<a id="interface-UiFiles"></a>

**`UiFiles`** · `src/backend/ui.py:24-78` · class · ×2 files · ×2 uses

```python
class UiFiles(StaticFiles)
```

The current build. Pages still open on a former build get its files while that build is kept.
