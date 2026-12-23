# `src/frontend/components/content/markdown/literalTags.ts`

Raw HTML tags the markdown renderer shows as text: tags its sanitizer would drop, and allowed tags left unpaired.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`remarkLiteralTags`](#interface-remarkLiteralTags) | function | ×1 | ×1 | Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text. | `src/frontend/components/content/markdown/literalTags.ts:82-92` |
| [`escapeLiteralTags`](#interface-escapeLiteralTags) | function | ×0 | ×0 | `htmlValues`, one markdown parent's raw HTML in order, with every tag that must show as text escaped. | `src/frontend/components/content/markdown/literalTags.ts:72-79` |

<a id="interface-remarkLiteralTags"></a>

**`remarkLiteralTags`** · `src/frontend/components/content/markdown/literalTags.ts:82-92` · function · ×1 files · ×1 uses

```ts
export function remarkLiteralTags(allowedTags: string[])
```

Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text.

<a id="interface-escapeLiteralTags"></a>

**`escapeLiteralTags`** · `src/frontend/components/content/markdown/literalTags.ts:72-79` · function · ×0 files · ×0 uses

```ts
export function escapeLiteralTags(htmlValues: string[], allowedTags: ReadonlySet<string>): string[]
```

`htmlValues`, one markdown parent's raw HTML in order, with every tag that must show as text escaped.
