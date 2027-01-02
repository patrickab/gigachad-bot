# `src/frontend/components/content/markdown/addresses.ts`

Blocks links and images in rendered markdown whose address is not known to be safe; safe links open in a new tab.

Meant for texts that belong to no folder, where a document-relative address would wrongly resolve against the app's own page. It runs after the sanitizer of Streamdown, the markdown renderer, and before the formula step, and replaces Streamdown's own hardening step, which copies the whole tree on every parse and lets such addresses through.

Consumes:
- A tree the sanitizer has already cleared of dangerous schemes; for the data image variant the sanitizer also keeps a `data:` image source
- Streamdown's placeholder address of an image that is still being written

Provides:
- Links with a scheme, a root-relative path or a `#` target, opened in a new tab without opener or referrer
- Images from http(s) or root-relative addresses; other links and images become a visible blocked note
- A variant that also loads base64 PNG, JPEG, GIF and WebP `data:` images
- Anchors with an id or name and no address stay in place with their content as jump targets

Invariants:
- It must run after the sanitizer: any scheme still present on a link counts as safe here
- Only listed address forms pass; an unforeseen one is blocked

Facts:
- SVG `data:` images stay blocked, because an SVG is a document of its own
- `//host` and `/\host` are blocked because browsers read them as another site; tabs and line breaks are removed before the check because browsers skip them
- A link element without an address is blocked unless it has an id or name
- A named anchor whose dangerous address the sanitizer removed cannot be told from a jump target, so it shows as plain text rather than blocked
- One unsafe address in a `srcset` drops the whole `srcset`, while the image itself stays if its `src` is safe
- It changes the tree in place

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/hast.ts`](hast.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`rehypeSafeAddresses`](#interface-rehypeSafeAddresses) | function | ×1 | ×2 | Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked. | `src/frontend/components/content/markdown/addresses.ts:74-76` |
| [`rehypeSafeAddressesAndDataImages`](#interface-rehypeSafeAddressesAndDataImages) | function | ×1 | ×1 | Rehype plugin: `rehypeSafeAddresses` that also loads images held in base64 raster `data:` addresses. | `src/frontend/components/content/markdown/addresses.ts:83-85` |
| [`rehypeSafeLinks`](#interface-rehypeSafeLinks) | function | ×1 | ×1 | Rehype plugin: `rehypeSafeAddresses` for links alone, where the host resolves the images. | `src/frontend/components/content/markdown/addresses.ts:88-90` |

<a id="interface-rehypeSafeAddresses"></a>

**`rehypeSafeAddresses`** · `src/frontend/components/content/markdown/addresses.ts:74-76` · function · ×1 files · ×2 uses

```ts
export function rehypeSafeAddresses()
```

Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked.

<a id="interface-rehypeSafeAddressesAndDataImages"></a>

**`rehypeSafeAddressesAndDataImages`** · `src/frontend/components/content/markdown/addresses.ts:83-85` · function · ×1 files · ×1 uses

```ts
export function rehypeSafeAddressesAndDataImages()
```

Rehype plugin: `rehypeSafeAddresses` that also loads images held in base64 raster `data:` addresses.

<a id="interface-rehypeSafeLinks"></a>

**`rehypeSafeLinks`** · `src/frontend/components/content/markdown/addresses.ts:88-90` · function · ×1 files · ×1 uses

```ts
export function rehypeSafeLinks()
```

Rehype plugin: `rehypeSafeAddresses` for links alone, where the host resolves the images.
