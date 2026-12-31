# `packages/memory-store/ts/repo_map/visualize/client/shell.ts`

The explorer page's frame: top bar buttons, collapsible sidebar and the closable, resizable page panel.

Consumes:
- Element ids of the page template (page.ts) for the regions, buttons and splitter
- The store's selection event, which reopens a closed page panel unless it clears the selection

Provides:
- Buttons for home, back, forward and theme
- Layout preferences that survive a page reload

Invariants:
- It only sizes and hides regions, never builds their content, and handles no keys
- During a splitter drag the pointer is captured and `#main` carries `dragging`, so the canvas sees neither the moves nor the release

State:
- localStorage keys `repo-map-sidebar-collapsed`, `repo-map-wiki-width` and `repo-map-wiki-closed`

Facts:
- The panel's width limits live in styles.css: while dragging, the width is read back from the layout and that value is stored
- The page panel reopens on a selection but not on a repository change, so a closed panel stays closed across a page reload
- Back and forward only step the browser history; the store follows by its own listeners

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`src/frontend/lib/repo-map/dom.ts`](../../../../../../src/frontend/lib/repo-map/dom.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mountShell`](#interface-mountShell) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/shell.ts:10-17` |

<a id="interface-mountShell"></a>

**`mountShell`** · `packages/memory-store/ts/repo_map/visualize/client/shell.ts:10-17` · function · ×1 files · ×1 uses

```ts
export function mountShell(app: ExplorerApp): void
```
