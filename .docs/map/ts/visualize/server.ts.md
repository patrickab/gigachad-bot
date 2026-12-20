# `ts/visualize/server.ts`

The viewer's local HTTP server: the page, its assets, and live listing, graphs, node pages and search index.

Graphs are read at each request; node pages and the search index come from one repository reader per viewer, which reuses a repository's last snapshot only while a check at the request shows it unchanged. No timer: an idle server reads nothing and new or changed repositories need no restart.

Consumes:
- listRepositories (ts/index.ts)
- createRepositoryReader, RepositoryNotFoundError, NodeNotFoundError (ts/visualize/graph.ts)
- ViewerAssets (ts/visualize/types.ts)

Provides:
- startViewer({port, host?, assets, root?, allowedHosts?}) -> {url, isLoopback, stop}
- isValidAllowedHost(entry): the one validity rule for allowed hosts, shared with the CLI
- GET /api/repositories, /api/graph?repository=, /api/page?repository=&node=, /api/search-index?repository=

Invariants:
- Binds 127.0.0.1 unless host is an IP literal or localhost; a taken port falls through to the next 20
- Every request first passes a Host-header check against DNS rebinding; a refused one is 403 and reads nothing; there is no authentication or TLS
- Without allowedHosts the Host must name the bound address (or a loopback name for a loopback bind) with the bound port
- An allowedHosts entry (DNS labels of letters, digits, hyphens joined by single dots) matches the Host name case-insensitively with any port or none; it only adds names, never disables the check
- An invalid allowedHosts entry rejects startViewer before binding, naming the entry
- Routes are exact matches of the URL path in a table; anything else is 404; no file path is derived from a URL
- Document routes: a missing parameter, an unknown or unavailable name and an unknown node are 404; other read failure is 500, as text/plain
- Takes assets as a value and never imports the page, client or loader

Facts:
- Allowed hosts are compared lower-cased against URL.hostname, so a numeric-looking entry like 1.2.3 is normalised by URL in the header and never matches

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
| [`isValidAllowedHost`](#interface-isValidAllowedHost) | function | ×1 | ×1 | Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. | `ts/visualize/server.ts:225-227` |
| [`startViewer`](#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no free… | `ts/visualize/server.ts:262-289` |
| [`Viewer`](#interface-Viewer) | interface | ×0 | ×0 |  | `ts/visualize/server.ts:58-65` |
| [`ViewerOptions`](#interface-ViewerOptions) | interface | ×0 | ×0 |  | `ts/visualize/server.ts:46-56` |

<a id="interface-isValidAllowedHost"></a>

**`isValidAllowedHost`** · `ts/visualize/server.ts:225-227` · function · ×1 files · ×1 uses

```ts
export function isValidAllowedHost(entry: string): boolean
```

Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`.

<a id="interface-startViewer"></a>

**`startViewer`** · `ts/visualize/server.ts:262-289` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
free port.

<a id="interface-Viewer"></a>

**`Viewer`** · `ts/visualize/server.ts:58-65` · interface · ×0 files · ×0 uses

```ts
export interface Viewer
```

<a id="interface-ViewerOptions"></a>

**`ViewerOptions`** · `ts/visualize/server.ts:46-56` · interface · ×0 files · ×0 uses

```ts
export interface ViewerOptions
```
