# `src/backend/routes/upstream.py`

Turns failures of the services the backend depends on into HTTP error answers, in one place for all routes.

Consumes:
- The three failure kinds of the upstream library: unavailable, broken contract, refused request

Provides:
- App-wide exception handlers: unreachable answers 503, an answer of unknown shape 502, a refusal keeps the upstream's own status

Invariants:
- Routes let upstream failures escape; catching them in a route bypasses this mapping

Facts:
- The upstream's error text reaches the client as `detail`
- This file defines no route; the handlers work only in an app that is created with them

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/upstream.py`](../../lib/upstream.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](../jupyter_service.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UPSTREAM_ERRORS`](#interface-UPSTREAM_ERRORS) | constant | ×2 | ×2 |  | `src/backend/routes/upstream.py:14` |

<a id="interface-UPSTREAM_ERRORS"></a>

**`UPSTREAM_ERRORS`** · `src/backend/routes/upstream.py:14` · constant · ×2 files · ×2 uses

```python
UPSTREAM_ERRORS
```
