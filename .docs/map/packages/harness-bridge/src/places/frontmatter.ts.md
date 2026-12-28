# `packages/harness-bridge/src/places/frontmatter.ts`

Splits a Markdown file into its YAML frontmatter and body, by one rule for every file format of the package.

Role, place and agent files, skills and Claude's agent files all open with frontmatter, so they are split here and read alike.

Consumes:
- Bun's YAML parser

Provides:
- Frontmatter and body of a text, or null when it has none
- The fields of the frontmatter, none for an empty one

Invariants:
- `---` lines may end in spaces, tabs or a carriage return, for every file kind

Facts:
- The body comes with `\n` line ends and without leading and trailing blank lines, also from a file with `\r\n`
- The library keeps accepting what it reads today: a stricter delimiter or parse rule here changes which installed files are read

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](../agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](../library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/skills/skills.ts`](../skills/skills.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseFrontmatter`](#interface-parseFrontmatter) | function | ×2 | ×3 | The fields of `yaml`, none when it is empty. Throws an `Error` naming what is wrong with it. | `packages/harness-bridge/src/places/frontmatter.ts:21-30` |
| [`readFrontmatter`](#interface-readFrontmatter) | function | ×2 | ×3 | Fields and body of a file that must have frontmatter. Throws the error `invalid` makes of what is wrong. | `packages/harness-bridge/src/places/frontmatter.ts:33-46` |
| [`splitFrontmatter`](#interface-splitFrontmatter) | function | ×2 | ×2 | null: the text has no frontmatter. The body comes without leading and trailing blank lines. | `packages/harness-bridge/src/places/frontmatter.ts:7-18` |

<a id="interface-parseFrontmatter"></a>

**`parseFrontmatter`** · `packages/harness-bridge/src/places/frontmatter.ts:21-30` · function · ×2 files · ×3 uses

```ts
export function parseFrontmatter(yaml: string): Record<string, unknown>
```

The fields of `yaml`, none when it is empty. Throws an `Error` naming what is wrong with it.

<a id="interface-readFrontmatter"></a>

**`readFrontmatter`** · `packages/harness-bridge/src/places/frontmatter.ts:33-46` · function · ×2 files · ×3 uses

```ts
export function readFrontmatter(
  text: string,
  invalid: (issues: string[]) => Error,
): { fields: Record<string, unknown>; body: string }
```

Fields and body of a file that must have frontmatter. Throws the error `invalid` makes of what is wrong.

<a id="interface-splitFrontmatter"></a>

**`splitFrontmatter`** · `packages/harness-bridge/src/places/frontmatter.ts:7-18` · function · ×2 files · ×2 uses

```ts
export function splitFrontmatter(text: string): { yaml: string; body: string } | null
```

null: the text has no frontmatter. The body comes without leading and trailing blank lines.
