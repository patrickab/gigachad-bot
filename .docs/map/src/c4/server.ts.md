# `src/c4/server.ts`

The diagram service's HTTP server: parses, lays out and edits LikeC4 sources for the Python backend.
Entry: The diagram service process (`node server.ts`), called by the Python backend

LikeC4 is a JavaScript library, so the backend reaches it through this small Node process. Each request carries the full workspace sources and saved positions, and the answer depends on nothing else; the backend owns storage and revisions.

Consumes:
- `C4_SERVICE_PORT`, which its launcher names: a start without it fails, 0 takes a free port; `C4_SERVICE_HOST`, by default 127.0.0.1
- Requests holding `sources` (relative `.c4` paths to text) and optional `snapshots`; edits add `ops` and an optional `home` file

Provides:
- `POST /model`: the drawn model of the given sources
- `POST /apply`: the sources, snapshots and model after a batch of edits
- `GET /health` for liveness checks
- Status 422 with a message meant for the user when a request cannot be honoured, 500 with a generic one for anything else
- A JSON line `ready` on stdout once it listens, with the port it really got

Invariants:
- Answers are a pure function of the request, which is what makes caching by body hash valid
- Source paths must be relative, end in `.c4` and hold no `..`

State:
- In-memory cache of recent model answers keyed by the request body's SHA-256: at most 8 answers and 32 MB, least recently used evicted first
- In-flight model renders, so identical concurrent requests share one run

Facts:
- The service has no authentication: it relies on being bound to loopback
- `/apply` refuses `ops` that is not a list, or an entry that names no known operation, before reading the sources; the other fields of an operation are not validated
- Request bodies over 8 MB are refused
- The newest answer stays cached even when it alone exceeds the size limit
- It listens only when started as the main script, so tests can import the server factory without opening the port

## Directory

- [`src/c4/`](../c4.md)

## Imports

- [`src/c4/layout.ts`](layout.ts.md)
- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/ops/plan.ts`](ops/plan.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/wire.ts`](wire.ts.md)
- [`src/c4/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createC4Server`](#interface-createC4Server) | constant | ×0 | ×0 |  | `src/c4/server.ts:123-129` |

<a id="interface-createC4Server"></a>

**`createC4Server`** · `src/c4/server.ts:123-129` · constant · ×0 files · ×0 uses

```ts
export const createC4Server
```
