# `packages/memory-store/ts/repo_map/cli/visualize.ts`

The default `repo-map` command: serves the map viewer in the browser or exports it as a static copy.

People use it to browse the maps of all repositories repo-map knows, opened on the start page or on one repository. The explorer service runs the same command permanently.

Consumes:
- An optional repository name or path, port, bind address, extra allowed host names or an export directory

Provides:
- A server that runs until SIGINT or SIGTERM and prints its URL as the last line once it listens
- With `--export`: a static copy without a server, printing the path of its index page

Invariants:
- The viewer's server, assets and export have to stay behind this file's dynamic load, so other commands do not load them; render and affected-tests load the viewer's `visualize/graph.ts` through `cli/repository.ts`

Facts:
- The default bind is loopback; a bind to a non-loopback address first prints that every machine reaching it can read the map
- The browser opens only for a loopback bind, outside an SSH session and without `--no-open`
- A reverse proxy's host name must be allowed with `--allow-host`; the printed URL stays the bound address
- Ports below 1024 are refused as usage errors; the default is 4321

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/cli/repository.ts`](repository.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/assets.ts`](../visualize/assets.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/export.ts`](../visualize/export.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](../visualize/server.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/visualize.ts:134-145` |

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/cli/visualize.ts:134-145` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
