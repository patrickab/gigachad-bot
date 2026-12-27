# `src/frontend/features/factory/panel/setup/commandLines.ts`

Commands of `factory.yaml` (argv lists) as lines of text and back. Quotes and backslashes group words as in a shell;…

## Directory

- [`src/frontend/features/factory/panel/setup/`](../setup.md)

## Imported by

- [`src/frontend/features/factory/panel/setup/setupValues.ts`](setupValues.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commandLines`](#interface-commandLines) | function | ×1 | ×2 | One line per command. Null for what no line can hold: an argument that spans lines, or a value that is no list of… | `src/frontend/features/factory/panel/setup/commandLines.ts:10-15` |
| [`parseCommandLines`](#interface-parseCommandLines) | function | ×1 | ×1 | The commands of `text`, empty lines left out. Throws on a quote that is not closed. | `src/frontend/features/factory/panel/setup/commandLines.ts:22-24` |

<a id="interface-commandLines"></a>

**`commandLines`** · `src/frontend/features/factory/panel/setup/commandLines.ts:10-15` · function · ×1 files · ×2 uses

```ts
export function commandLines(commands: unknown): string | null
```

One line per command. Null for what no line can hold: an argument that spans lines, or a value that is no list of commands.

<a id="interface-parseCommandLines"></a>

**`parseCommandLines`** · `src/frontend/features/factory/panel/setup/commandLines.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function parseCommandLines(text: string): string[][]
```

The commands of `text`, empty lines left out. Throws on a quote that is not closed.
