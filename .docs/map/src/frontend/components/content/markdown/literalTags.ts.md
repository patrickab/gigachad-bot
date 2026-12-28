# `src/frontend/components/content/markdown/literalTags.ts`

Makes unknown or unclosed HTML tags in markdown show as text instead of vanishing or breaking the formatting.

Models write tags like `<skill>` that the sanitizer would silently drop, and a lone `<b>` would make the rest of a paragraph bold. This markdown plugin escapes such tags before the HTML is parsed.

Consumes:
- The allowed tag names of the renderer's sanitize schema, passed in by the markdown component
- The raw HTML nodes of each markdown parent, in order

Provides:
- Tags outside the allowed list, and allowed ones without a partner other than void tags such as `<br>`, rendered as literal text

Invariants:
- The allowed list must be the sanitizer's own, or tags are escaped that would render, or dropped that should show
- Tags are paired across sibling HTML nodes of one parent, because the parser splits `<b>x</b>` into two nodes

Facts:
- Only the `<` is escaped, as `&lt;`, which the later raw HTML step turns back into text
- An open `<details>` whose first tag is a closed `<summary>` is left alone: its end may still be streaming in

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`remarkLiteralTags`](#interface-remarkLiteralTags) | function | ×1 | ×1 | Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text. | `src/frontend/components/content/markdown/literalTags.ts:81-91` |
| [`escapeLiteralTags`](#interface-escapeLiteralTags) | function | ×0 | ×0 | `htmlValues` with every tag that must show as text escaped. They are all raw HTML of one markdown parent, in order:… | `src/frontend/components/content/markdown/literalTags.ts:71-78` |

<a id="interface-remarkLiteralTags"></a>

**`remarkLiteralTags`** · `src/frontend/components/content/markdown/literalTags.ts:81-91` · function · ×1 files · ×1 uses

```ts
export function remarkLiteralTags(allowedTags: string[])
```

Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text.

<a id="interface-escapeLiteralTags"></a>

**`escapeLiteralTags`** · `src/frontend/components/content/markdown/literalTags.ts:71-78` · function · ×0 files · ×0 uses

```ts
export function escapeLiteralTags(htmlValues: string[], allowedTags: ReadonlySet<string>): string[]
```

`htmlValues` with every tag that must show as text escaped.
They are all raw HTML of one markdown parent, in order: remark splits `<b>x</b>` into two of them.
