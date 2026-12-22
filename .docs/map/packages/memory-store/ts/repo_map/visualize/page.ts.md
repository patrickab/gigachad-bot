# `packages/memory-store/ts/repo_map/visualize/page.ts`

The viewer's HTML: one template for the served page and the static copy, plus the content security policy both carry.

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/assets.ts`](assets.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderPage`](#interface-renderPage) | function | ×1 | ×2 | The page; `vendorScriptNames` are the file names of vendor/'s scripts, loaded in that order. | `packages/memory-store/ts/repo_map/visualize/page.ts:55-99` |
| [`CONTENT_SECURITY_POLICY`](#interface-CONTENT_SECURITY_POLICY) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/page.ts:20-29` |

<a id="interface-renderPage"></a>

**`renderPage`** · `packages/memory-store/ts/repo_map/visualize/page.ts:55-99` · function · ×1 files · ×2 uses

```ts
export function renderPage(vendorScriptNames: readonly string[], isStaticCopy: boolean): string
```

The page; `vendorScriptNames` are the file names of vendor/'s scripts, loaded in that order.

<a id="interface-CONTENT_SECURITY_POLICY"></a>

**`CONTENT_SECURITY_POLICY`** · `packages/memory-store/ts/repo_map/visualize/page.ts:20-29` · constant · ×0 files · ×0 uses

```ts
export const CONTENT_SECURITY_POLICY
```
