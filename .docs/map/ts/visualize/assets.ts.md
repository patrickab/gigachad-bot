# `ts/visualize/assets.ts`

Loads the viewer's assets: bundles the client script in memory and reads the stylesheet and vendored libraries.

The only code reading the package's own viewer files; the server and the export take the result as a value.

Consumes:
- ts/visualize/client.ts bundled with Bun.build
- ts/visualize/styles.css and every file of ts/visualize/vendor/
- PAGE and STATIC_PAGE (ts/visualize/page.ts)

Provides:
- loadViewerAssets() -> ViewerAssets

Invariants:
- The client is one classic iife script that loads from file://; nothing is written to disk
- Assets are located beside this module, so it works wherever the package is installed
- A bundle that fails or yields other than one output throws

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/visualize/page.ts`](page.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/cli/visualize.ts`](../cli/visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadViewerAssets`](#interface-loadViewerAssets) | function | ×1 | ×2 |  | `ts/visualize/assets.ts:36-39` |

<a id="interface-loadViewerAssets"></a>

**`loadViewerAssets`** · `ts/visualize/assets.ts:36-39` · function · ×1 files · ×2 uses

```ts
export async function loadViewerAssets(): Promise<ViewerAssets>
```
