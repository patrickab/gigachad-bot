# `packages/memory-store/ts/repo_map/visualize/server.ts`

The map viewer's local web server: serves the page, its assets and the map data of every known, available repository.

Lets a person browse repository maps in a browser. Map data is read, or the kept read checked for changes, when a request asks for it, so an idle server does no work and new or changed repositories appear without a restart.

Consumes:
- The loaded viewer assets, passed in as a value
- The listing of known repositories and the graph module's reader for graphs, summaries, pages and search indexes

Provides:
- The routes `/api/repositories`, `/api/graph`, `/api/summary`, `/api/page` and `/api/search-index`, beside the page and its assets
- Graph and summary answers carry the repository's revision as `ETag`; a request naming it in `If-None-Match` gets 304 without a body
- A handle with the bound URL, whether it is loopback only, and a stop that closes all connections
- The one check of a valid extra host name, shared with the command line

Invariants:
- Every request passes the Host header check before anything is read; a refused one gets 403. This guards against DNS rebinding
- Paths match a fixed table exactly; a page request's node id becomes a file path only after it matched a file of the map
- Missing parameters, unknown or unavailable repositories and unknown nodes are 404, any other read failure 500

State:
- One repository reader per server, which keeps snapshots in memory

Facts:
- There is no authentication: binding to a non-loopback address serves every machine that reaches it
- It binds 127.0.0.1 by default and accepts only IP literals or `localhost` as address
- When the preferred port is taken, it tries the 20 following ones, so the bound port can differ from the requested one
- Extra allowed hosts are for a local reverse proxy: they match with any port and never switch the check off
- Bound to an unspecified address, it accepts `localhost` and any IP literal with the bound port, but no other name unless allowed
- The request method is not checked: every method is answered like GET
- `If-None-Match` is compared as one value with its quotes removed; a list or a weak tag never matches

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](graph.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/visualize.ts`](../cli/visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isValidAllowedHost`](#interface-isValidAllowedHost) | function | ×1 | ×1 | Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. | `packages/memory-store/ts/repo_map/visualize/server.ts:260-262` |
| [`startViewer`](#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no free… | `packages/memory-store/ts/repo_map/visualize/server.ts:297-324` |
| [`Viewer`](#interface-Viewer) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/server.ts:62-69` |
| [`ViewerOptions`](#interface-ViewerOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/server.ts:50-60` |

<a id="interface-isValidAllowedHost"></a>

**`isValidAllowedHost`** · `packages/memory-store/ts/repo_map/visualize/server.ts:260-262` · function · ×1 files · ×1 uses

```ts
export function isValidAllowedHost(entry: string): boolean
```

Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`.

<a id="interface-startViewer"></a>

**`startViewer`** · `packages/memory-store/ts/repo_map/visualize/server.ts:297-324` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
free port.

<a id="interface-Viewer"></a>

**`Viewer`** · `packages/memory-store/ts/repo_map/visualize/server.ts:62-69` · interface · ×0 files · ×0 uses

```ts
export interface Viewer
```

<a id="interface-ViewerOptions"></a>

**`ViewerOptions`** · `packages/memory-store/ts/repo_map/visualize/server.ts:50-60` · interface · ×0 files · ×0 uses

```ts
export interface ViewerOptions
```
