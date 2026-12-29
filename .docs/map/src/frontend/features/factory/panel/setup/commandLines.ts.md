# `src/frontend/features/factory/panel/setup/commandLines.ts`

Converts `factory.yaml` command lists to editable lines of text and back

Consumes:
- Commands as lists of argument words

Provides:
- One quoted line per command, or nothing for a value lines cannot show
- Parsing lines back to argument lists, failing on an unclosed quote

Facts:
- The factory runs commands without a shell: `&&`, pipes and variables stay literal words
- Unlike a shell, a backslash inside double quotes escapes any following character
- An argument containing a newline cannot be shown as a line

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
