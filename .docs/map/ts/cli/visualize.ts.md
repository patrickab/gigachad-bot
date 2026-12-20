# `ts/cli/visualize.ts`

The default `repo-map` command: serves the map viewer or exports a static copy of it.

Loaded only by ts/cli.ts by dynamic import, so no API call or other subcommand loads the viewer.

Consumes:
- loadViewerAssets, startViewer, isValidAllowedHost, exportViewer (ts/visualize)
- resolveRepositoryArgument (ts/cli/repository.ts)

Provides:
- run(args) -> exit code

Invariants:
- Flags: --no-open, --port (1024-65535, default 4321), --host, --allow-host <name> (repeatable), --export <dir>; a value never starts with `-`; at most one positional; violations exit 2
- An --allow-host value the server's isValidAllowedHost refuses is a usage error (exit 2), also with --export; otherwise --export ignores it
- A browser opens only for a loopback bind, outside SSH, without --no-open; it is started without a shell and a failed launch is ignored
- A non-loopback bind first prints a warning that the map is readable by every machine reaching it
- The URL printed is the bound one (never an allowed host) and is the last line; the process ends with 0 on SIGINT or SIGTERM
- --export writes the static copy and prints the path of index.html; no server

## Directory

- [`ts/cli/`](../cli.md)

## Imports

- [`ts/cli/repository.ts`](repository.ts.md)
- [`ts/visualize/assets.ts`](../visualize/assets.ts.md)
- [`ts/visualize/export.ts`](../visualize/export.ts.md)
- [`ts/visualize/server.ts`](../visualize/server.ts.md)

## Imported by

- [`ts/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `ts/cli/visualize.ts:134-145` |

<a id="interface-run"></a>

**`run`** · `ts/cli/visualize.ts:134-145` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
