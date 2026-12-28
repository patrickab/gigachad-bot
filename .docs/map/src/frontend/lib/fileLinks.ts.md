# `src/frontend/lib/fileLinks.ts`

Recognises local file paths in agent answers and turns them into links that open the file

Agents name files as markdown links or as inline code. This file decides which of them are local paths, resolves them against the working directory, and rewrites inline code paths into links while markdown is processed.

Provides:
- The absolute path a link names, or null for web addresses, anchors and API paths
- A markdown plugin that links inline code holding exactly one path

Invariants:
- Recognition of inline code is deliberately narrow: commands such as /compact, fractions and text with spaces must stay code
- Resolving a link must not throw on malformed percent escapes: it runs while an answer renders, and half-streamed URLs end inside an escape

Facts:
- A link whose percent escapes do not decode is taken as written, as a whole: its valid escapes stay encoded too
- Colons in generated links are percent-encoded, because the URL sanitizer reads a colon before any slash as a scheme
- A trailing line and column number is dropped, so links open the file and not the line
- `~/` is replaced by the home directory the base path lies in (`/home/<name>` or `/Users/<name>`); with any other base it stays for the file API to expand
- Adapted from the MIT-licensed ompweb project; its copyright line must stay

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../features/pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveLocalFileHref`](#interface-resolveLocalFileHref) | function | ×2 | ×2 | Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths). | `src/frontend/lib/fileLinks.ts:21-36` |
| [`remarkInlineCodeFileLinks`](#interface-remarkInlineCodeFileLinks) | function | ×1 | ×1 | Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays. | `src/frontend/lib/fileLinks.ts:54-65` |

<a id="interface-resolveLocalFileHref"></a>

**`resolveLocalFileHref`** · `src/frontend/lib/fileLinks.ts:21-36` · function · ×2 files · ×2 uses

```ts
export function resolveLocalFileHref(href: string, base: string): string | null
```

Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths).

- Relative paths resolve against `base`, a trailing `:line[:col]` is dropped, `~/` becomes the home directory `base` lies in, else it stays for the file API to expand

<a id="interface-remarkInlineCodeFileLinks"></a>

**`remarkInlineCodeFileLinks`** · `src/frontend/lib/fileLinks.ts:54-65` · function · ×1 files · ×1 uses

```ts
export function remarkInlineCodeFileLinks()
```

Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays.
