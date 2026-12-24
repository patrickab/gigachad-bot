# `packages/memory-store/ts/repo_map/visualize/assets.ts`

Loads the map viewer's page, bundled browser script, stylesheet, fonts and vendored libraries into memory.

Gives the viewer's server and its static export everything they deliver besides map data, as plain values. It bundles the browser code on the fly, so the viewer needs no build step and works wherever the package is installed.

Consumes:
- Bun's bundler, so it runs under Bun only
- The package's own viewer files beside this module: browser entry, stylesheets, `client/`, `vendor/` and `fonts/`

Provides:
- Both page variants, one classic browser script, one stylesheet and every vendor file by name

Invariants:
- The browser code must bundle into exactly one output, or loading throws with the bundler's messages
- The bundle is a classic script, so the static copy also loads from `file://`

Facts:
- The stylesheet is fonts, then `styles.css`, then every `client/*.css` in file-name order: a new panel stylesheet is picked up without registration, and its name decides the cascade
- Every `.js` file in `vendor/` is loaded by the page in file-name order; other vendor files, such as licences, are only delivered
- Fonts are inlined as data URLs because the page's security policy allows no other font source; a new font needs an entry in the font list here
- Everything is read again on each call and nothing is written to disk

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/visualize/page.ts`](page.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/visualize.ts`](../cli/visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadViewerAssets`](#interface-loadViewerAssets) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/assets.ts:69-84` |

<a id="interface-loadViewerAssets"></a>

**`loadViewerAssets`** · `packages/memory-store/ts/repo_map/visualize/assets.ts:69-84` · function · ×1 files · ×2 uses

```ts
export async function loadViewerAssets(): Promise<ViewerAssets>
```
