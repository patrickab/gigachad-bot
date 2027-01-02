# `src/backend/routes/upstream.py`

Turns failures of previews and of services the backend uses into HTTP errors, for routes that let them escape.

Consumes:
- The three failure kinds of the upstream library: unavailable, broken contract, refused request with an optional reason
- The previews' `PreviewError`: a preview could not be set up, for example without a free port

Provides:
- App-wide exception handlers: unreachable and a failed preview answer 503, an answer of unknown shape 502, a refusal keeps the upstream's own status

Invariants:
- A route that catches such a failure bypasses this mapping, as the repo-map proxy does to answer in plain text and the task preview routes do to answer 502

Facts:
- The error's text reaches the client as `detail`; for a refusal that names its reason `detail` is instead `{code: <reason>, message: <text>}`
- This file defines no route; the handlers work only in an app that is created with them

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/previews/preview_runtime.py`](../../lib/previews/preview_runtime.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](../jupyter_service.py.md)
- [`src/backend/routes/thread_workspace.py`](thread_workspace.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UPSTREAM_ERRORS`](#interface-UPSTREAM_ERRORS) | constant | ×3 | ×3 |  | `src/backend/routes/upstream.py:21-23` |

<a id="interface-UPSTREAM_ERRORS"></a>

**`UPSTREAM_ERRORS`** · `src/backend/routes/upstream.py:21-23` · constant · ×3 files · ×3 uses

```python
UPSTREAM_ERRORS
```
