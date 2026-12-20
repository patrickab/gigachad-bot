# `src/frontend/lib/fileLinks.ts`

Local file links in agent answers, after kahme247/ompweb `lib/file-links.ts` (MIT, Copyright (c) 2026 agegr).

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../features/pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveLocalFileHref`](#interface-resolveLocalFileHref) | function | ×2 | ×2 | Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths). | `src/frontend/lib/fileLinks.ts:12-25` |
| [`remarkInlineCodeFileLinks`](#interface-remarkInlineCodeFileLinks) | function | ×1 | ×1 | Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays. | `src/frontend/lib/fileLinks.ts:43-54` |

<a id="interface-resolveLocalFileHref"></a>

**`resolveLocalFileHref`** · `src/frontend/lib/fileLinks.ts:12-25` · function · ×2 files · ×2 uses

```ts
export function resolveLocalFileHref(href: string, base: string): string | null
```

Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths).

- Relative paths resolve against `base`, a trailing `:line[:col]` is dropped, `~/` stays for the file API to expand

<a id="interface-remarkInlineCodeFileLinks"></a>

**`remarkInlineCodeFileLinks`** · `src/frontend/lib/fileLinks.ts:43-54` · function · ×1 files · ×1 uses

```ts
export function remarkInlineCodeFileLinks()
```

Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays.
