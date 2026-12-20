# `ts/visualize/page.ts`

The viewer's HTML template for the served page and the static copy, with the content security policy.

Provides:
- renderPage(vendorScriptNames, isStaticCopy) -> the page's HTML
- CONTENT_SECURITY_POLICY
- Top bar elements client.ts and client/shell.ts look up by id: history back/forward, home, sidebar and page-panel toggles, theme, live and repository name

Invariants:
- The two pages differ only in the static copy loading ./graph.js before the client
- Vendor scripts come from the given file names, before the client; no hand-kept list
- Regions #sidebar, #canvas, #wiki, #palette are empty and keep their ids; panels fill them
- #wiki sits inside the #wiki-frame aside beside the #splitter drag handle and the close button, so the region holds only the panel's content
- Only classic scripts, since browsers refuse module scripts from file://
- The policy names no remote origin; `file:` stands beside 'self' for Firefox on file://
- All URLs are relative and name files of the fixed layout shared by server and static copy
- `body[data-view]` selects the start list or the graph view

Facts:
- The top bar holds no search field or state filter: search is the palette (Ctrl+K), the state filter and imports switch are the canvas's overlay

## Directory

- [`ts/visualize/`](../visualize.md)

## Imported by

- [`ts/visualize/assets.ts`](assets.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderPage`](#interface-renderPage) | function | ×1 | ×2 | The page; `vendorScriptNames` are the file names of vendor/'s scripts, loaded in that order. | `ts/visualize/page.ts:55-99` |
| [`CONTENT_SECURITY_POLICY`](#interface-CONTENT_SECURITY_POLICY) | constant | ×0 | ×0 |  | `ts/visualize/page.ts:20-29` |

<a id="interface-renderPage"></a>

**`renderPage`** · `ts/visualize/page.ts:55-99` · function · ×1 files · ×2 uses

```ts
export function renderPage(vendorScriptNames: readonly string[], isStaticCopy: boolean): string
```

The page; `vendorScriptNames` are the file names of vendor/'s scripts, loaded in that order.

<a id="interface-CONTENT_SECURITY_POLICY"></a>

**`CONTENT_SECURITY_POLICY`** · `ts/visualize/page.ts:20-29` · constant · ×0 files · ×0 uses

```ts
export const CONTENT_SECURITY_POLICY
```
