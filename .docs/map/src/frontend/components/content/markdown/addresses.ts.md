# `src/frontend/components/content/markdown/addresses.ts`

Which link and image addresses of a text without a folder of its own may leave it: the last step after Streamdown's…

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/hast.ts`](hast.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`rehypeSafeAddresses`](#interface-rehypeSafeAddresses) | function | ×1 | ×1 | Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked. | `src/frontend/components/content/markdown/addresses.ts:65-67` |

<a id="interface-rehypeSafeAddresses"></a>

**`rehypeSafeAddresses`** · `src/frontend/components/content/markdown/addresses.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function rehypeSafeAddresses()
```

Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked.
