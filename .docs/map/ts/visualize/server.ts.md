# `ts/visualize/server.ts`

The viewer's local HTTP server: serves the page, its assets and the live repository listing and graphs.

No state of a repository is kept between requests: an idle server reads nothing and new or changed repositories need no restart.

Consumes:
- listRepositories (ts/index.ts)
- readRepositoryGraph, RepositoryNotFoundError (ts/visualize/graph.ts)
- ViewerAssets (ts/visualize/types.ts)

Provides:
- startViewer({port, host?, assets, root?}) -> {url, isLoopback, stop}

Invariants:
- Binds 127.0.0.1 unless host is an IP literal or localhost; a taken port falls through to the next 20
- Every request first passes a Host-header check against DNS rebinding; a refused one is 403 and reads nothing; there is no authentication or TLS
- Routes are exact matches of the URL path in a table; anything else is 404; no file path is derived from a URL
- /api/graph: missing parameter, unknown or unavailable name is 404; other read failure is 500, as text/plain
- Takes assets as a value and never imports the page, client or loader

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/graph.ts`](graph.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/cli/visualize.ts`](../cli/visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startViewer`](#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host, an address that cannot be bound or no free port. | `ts/visualize/server.ts:204-224` |
| [`Viewer`](#interface-Viewer) | interface | ×0 | ×0 |  | `ts/visualize/server.ts:46-53` |
| [`ViewerOptions`](#interface-ViewerOptions) | interface | ×0 | ×0 |  | `ts/visualize/server.ts:36-44` |

<a id="interface-startViewer"></a>

**`startViewer`** · `ts/visualize/server.ts:204-224` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host, an address that cannot be bound or no free port.

<a id="interface-Viewer"></a>

**`Viewer`** · `ts/visualize/server.ts:46-53` · interface · ×0 files · ×0 uses

```ts
export interface Viewer
```

<a id="interface-ViewerOptions"></a>

**`ViewerOptions`** · `ts/visualize/server.ts:36-44` · interface · ×0 files · ×0 uses

```ts
export interface ViewerOptions
```
