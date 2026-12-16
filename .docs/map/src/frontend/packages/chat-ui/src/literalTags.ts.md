# `src/frontend/packages/chat-ui/src/literalTags.ts`

Raw HTML tags the markdown renderer shows as text: tags its sanitizer would drop, and allowed tags left unpaired.

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`remarkLiteralTags`](#interface-remarkLiteralTags) | function | ×1 | ×1 | Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text. | `src/frontend/packages/chat-ui/src/literalTags.ts:77-87` |
| [`escapeLiteralTags`](#interface-escapeLiteralTags) | function | ×0 | ×0 | `htmlValues`, one markdown parent's raw HTML in order, with every tag that must show as text escaped. | `src/frontend/packages/chat-ui/src/literalTags.ts:67-74` |

<a id="interface-remarkLiteralTags"></a>

**`remarkLiteralTags`** · `src/frontend/packages/chat-ui/src/literalTags.ts:77-87` · function · ×1 files · ×1 uses

```ts
export function remarkLiteralTags(allowedTags: string[])
```

Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text.

<a id="interface-escapeLiteralTags"></a>

**`escapeLiteralTags`** · `src/frontend/packages/chat-ui/src/literalTags.ts:67-74` · function · ×0 files · ×0 uses

```ts
export function escapeLiteralTags(htmlValues: string[], allowedTags: ReadonlySet<string>): string[]
```

`htmlValues`, one markdown parent's raw HTML in order, with every tag that must show as text escaped.
