# `ts/visualize/page.ts`

The viewer's HTML template for the served page and the static copy, with the content security policy.

Provides:
- PAGE, STATIC_PAGE, CONTENT_SECURITY_POLICY

Invariants:
- The two pages differ only in STATIC_PAGE loading ./graph.js before the client
- Only classic scripts, since browsers refuse module scripts from file://
- The policy names no remote origin; `file:` stands beside 'self' for Firefox on file://
- All URLs are relative and name files of the fixed layout shared by server and static copy
- `body[data-view]` selects the start list or the graph view

## Directory

- [`ts/visualize/`](../visualize.md)

## Imported by

- [`ts/visualize/assets.ts`](assets.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PAGE`](#interface-PAGE) | constant | ×1 | ×1 | The served page. | `ts/visualize/page.ts:78` |
| [`STATIC_PAGE`](#interface-STATIC_PAGE) | constant | ×1 | ×1 | The static copy's page: the document comes from the sibling `graph.js`. | `ts/visualize/page.ts:81` |
| [`CONTENT_SECURITY_POLICY`](#interface-CONTENT_SECURITY_POLICY) | constant | ×0 | ×0 |  | `ts/visualize/page.ts:13-21` |

<a id="interface-PAGE"></a>

**`PAGE`** · `ts/visualize/page.ts:78` · constant · ×1 files · ×1 uses

```ts
export const PAGE
```

The served page.

<a id="interface-STATIC_PAGE"></a>

**`STATIC_PAGE`** · `ts/visualize/page.ts:81` · constant · ×1 files · ×1 uses

```ts
export const STATIC_PAGE
```

The static copy's page: the document comes from the sibling `graph.js`.

<a id="interface-CONTENT_SECURITY_POLICY"></a>

**`CONTENT_SECURITY_POLICY`** · `ts/visualize/page.ts:13-21` · constant · ×0 files · ×0 uses

```ts
export const CONTENT_SECURITY_POLICY
```
