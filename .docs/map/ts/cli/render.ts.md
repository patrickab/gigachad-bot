# `ts/cli/render.ts`

The `repo-map render` command: writes a repository's map as markdown files and lists what changed.

Loaded only by ts/cli.ts by dynamic import.

Consumes:
- renderMap (ts/render/render.ts)
- resolveRepositoryArgument (ts/cli/repository.ts)

Provides:
- run(args) -> exit code

Invariants:
- Exactly one positional; --out is resolved against the current directory, default the repository's .docs
- stdout lists `written <path>` and `removed <path>` once the render is done
- stderr lists files parsed with errors when any; stdout never does
- Usage errors exit 2 and render nothing

## Directory

- [`ts/cli/`](../cli.md)

## Imports

- [`ts/cli/repository.ts`](repository.ts.md)
- [`ts/render/render.ts`](../render/render.ts.md)

## Imported by

- [`ts/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run`](#interface-run) | function | ×0 | ×0 |  | `ts/cli/render.ts:48-65` |

<a id="interface-run"></a>

**`run`** · `ts/cli/render.ts:48-65` · function · ×0 files · ×0 uses

```ts
export async function run(args: readonly string[]): Promise<number>
```
