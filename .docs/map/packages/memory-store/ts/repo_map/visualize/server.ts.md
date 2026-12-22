# `packages/memory-store/ts/repo_map/visualize/server.ts`

The viewer's server: `startViewer` of the contract repo-map-viewer serves the page, its assets and every known…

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
| [`isValidAllowedHost`](#interface-isValidAllowedHost) | function | ×1 | ×1 | Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. | `packages/memory-store/ts/repo_map/visualize/server.ts:225-227` |
| [`startViewer`](#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no free… | `packages/memory-store/ts/repo_map/visualize/server.ts:262-289` |
| [`Viewer`](#interface-Viewer) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/server.ts:58-65` |
| [`ViewerOptions`](#interface-ViewerOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/server.ts:46-56` |

<a id="interface-isValidAllowedHost"></a>

**`isValidAllowedHost`** · `packages/memory-store/ts/repo_map/visualize/server.ts:225-227` · function · ×1 files · ×1 uses

```ts
export function isValidAllowedHost(entry: string): boolean
```

Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`.

<a id="interface-startViewer"></a>

**`startViewer`** · `packages/memory-store/ts/repo_map/visualize/server.ts:262-289` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
free port.

<a id="interface-Viewer"></a>

**`Viewer`** · `packages/memory-store/ts/repo_map/visualize/server.ts:58-65` · interface · ×0 files · ×0 uses

```ts
export interface Viewer
```

<a id="interface-ViewerOptions"></a>

**`ViewerOptions`** · `packages/memory-store/ts/repo_map/visualize/server.ts:46-56` · interface · ×0 files · ×0 uses

```ts
export interface ViewerOptions
```
