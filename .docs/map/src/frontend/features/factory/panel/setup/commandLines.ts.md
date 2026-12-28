# `src/frontend/features/factory/panel/setup/commandLines.ts`

Turns the commands of `factory.yaml` (argv lists) into lines of text and back. Only quotes and backslashes work as in a…

## Directory

- [`src/frontend/features/factory/panel/setup/`](../setup.md)

## Imported by

- [`src/frontend/features/factory/panel/setup/setupValues.ts`](setupValues.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commandLines`](#interface-commandLines) | function | ×1 | ×2 | One line per command; null for an argument that spans lines or a value that is no list of commands. | `src/frontend/features/factory/panel/setup/commandLines.ts:10-15` |
| [`parseCommandLines`](#interface-parseCommandLines) | function | ×1 | ×1 | Leaves out empty lines; throws on a quote that is not closed. | `src/frontend/features/factory/panel/setup/commandLines.ts:22-24` |

<a id="interface-commandLines"></a>

**`commandLines`** · `src/frontend/features/factory/panel/setup/commandLines.ts:10-15` · function · ×1 files · ×2 uses

```ts
export function commandLines(commands: unknown): string | null
```

One line per command; null for an argument that spans lines or a value that is no list of commands.

<a id="interface-parseCommandLines"></a>

**`parseCommandLines`** · `src/frontend/features/factory/panel/setup/commandLines.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function parseCommandLines(text: string): string[][]
```

Leaves out empty lines; throws on a quote that is not closed.
