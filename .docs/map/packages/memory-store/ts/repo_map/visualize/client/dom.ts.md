# `packages/memory-store/ts/repo_map/visualize/client/dom.ts`

Small DOM helpers of the explorer page, among them the one place where HTML is inserted into it.

Consumes:
- Looked-up elements that already exist: from the page template, from markup a panel inserted, or created by client.ts

Provides:
- Element lookup, HTML insertion and error-to-text conversion for the page's browser modules

Invariants:
- HTML may be inserted only when its document strings were escaped, or its markdown went through marked and DOMPurify; the function itself checks nothing

Facts:
- The lookup casts a missing element away: a wrong selector fails at first use, not at the lookup
- The page's content security policy is the second layer against injected markup

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](canvas.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/shell.ts`](shell.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](wiki.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`$`](#interface-$) | function | ×5 | ×49 | The element `selector` names; the page template guarantees it exists. | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:9-11` |
| [`insertHtml`](#interface-insertHtml) | function | ×5 | ×21 |  | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:13-16` |
| [`errorMessage`](#interface-errorMessage) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:18-20` |

<a id="interface-$"></a>

**`$`** · `packages/memory-store/ts/repo_map/visualize/client/dom.ts:9-11` · function · ×5 files · ×49 uses

```ts
export function $(selector: string, root: ParentNode = document): HTMLElement
```

The element `selector` names; the page template guarantees it exists.

<a id="interface-insertHtml"></a>

**`insertHtml`** · `packages/memory-store/ts/repo_map/visualize/client/dom.ts:13-16` · function · ×5 files · ×21 uses

```ts
export function insertHtml(element: HTMLElement, html: string): void
```

<a id="interface-errorMessage"></a>

**`errorMessage`** · `packages/memory-store/ts/repo_map/visualize/client/dom.ts:18-20` · function · ×4 files · ×5 uses

```ts
export function errorMessage(error: unknown): string
```
