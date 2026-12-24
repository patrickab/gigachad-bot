# `packages/memory-store/ts/repo_map/visualize/page.ts`

The map viewer's HTML page, in a served and a static variant, with its content security policy.

One template serves both the running viewer and its copy on disk. It holds only the frame: top bar, start page and the empty regions that the browser code fills.

Consumes:
- The file names of the vendored scripts, in loading order

Provides:
- The element ids and `graph-only` classes that the browser code and stylesheets address
- A content security policy without any remote origin, carried in the page itself

Invariants:
- The region ids `sidebar`, `canvas`, `wiki` and `palette` must not be renamed: each panel module builds its own content inside
- Every URL is relative and names a file of the layout that server and static copy share, except the static copy's own `graph.js`, which the server does not serve
- Vendored scripts load before the client, and the static copy's data script loads between them and the client
- Only classic scripts: browsers refuse module scripts from `file://`

Facts:
- The two variants differ only in the static copy's extra `graph.js`
- `file:` stands beside `'self'` in the policy because Firefox may not match `'self'` for a page opened from disk
- The `wiki` element belongs to its panel alone, so the drag handle and close button sit in the frame around it
- Both views live in this one page; `data-view` on the body decides which shows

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
