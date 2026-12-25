# `packages/memory-store/ts/repo_map/visualize/client/app.ts`

The map explorer page's central store: shown repository, selection, theme, URL navigation and live graph reload.

The explorer is the browser page that shows a repository's map. Its panels (sidebar, canvas, page panel, search) never call each other: they ask this store for a change and react to the events it sends. It also keeps a served page up to date by polling the graph while a repository is shown.

Consumes:
- The URL fragment, parsed and written by client-lib.ts: the source of the shown repository and the selected node; without a fragment, a static copy's `openRepository` names the repository
- Repository list and graph from data.ts, either embedded in a static copy or fetched from the server, which answers a poll naming the held revision with nothing
- localStorage key `repo-map-theme`; without a stored value the system's colour preference decides

Provides:
- Synchronous events after each state change, delivered to panels in subscription order
- One new browser history entry per user selection or repository change, none when the target is already shown
- A load error of the current view as state and event, for the page's error displays
- History stepping by Alt+Left/Right and mouse buttons 3/4 for the whole page

Invariants:
- A `graph` event always belongs to the shown repository: each repository change bumps a generation and older loads end without effect
- Applying an unchanged fragment produces no event, because the browser may fire both popstate and hashchange for one step
- The state change itself stays in the pure `transition`, which is tested without a browser

State:
- The explorer state, the id-to-node index and the view generation live in the closure of the one created app; the theme is kept in localStorage, and after a page reload the URL fragment restores repository and selection

Facts:
- The browser's own handling of the history keys and buttons is prevented, else one press would take two steps
- The reload loop pauses for the longer of 10 s and ten times the last round's duration, which covers the fetch and applying its answer; a static copy loads once and never loops
- The graph's JSON text is the only test of a changed map: a new revision with the same text triggers no `graph` event, since the revision also moves when the map does not
- A different key or list order in the JSON also counts as changed
- A non-empty fragment that does not start with `#/` is ignored as an in-page anchor while the page is open; at page load it leads to the start view
- The selected id may name no node of the graph; consumers must handle a missing node
- A failed repository list load is reported only on the start view; in a repository view it is swallowed

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/dom.ts`](dom.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](canvas.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/shell.ts`](shell.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](wiki.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExplorerApp`](#interface-ExplorerApp) | interface | ×6 | ×11 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:60-74` |
| [`ExplorerEvent`](#interface-ExplorerEvent) | type | ×5 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:45-58` |
| [`createExplorerApp`](#interface-createExplorerApp) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-250` |
| [`ExplorerState`](#interface-ExplorerState) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:31-43` |
| [`SelectionSource`](#interface-SelectionSource) | type | ×0 | ×0 | Who changed the selection. The canvas keeps its camera for "canvas" and moves it to the node for every other source. | `packages/memory-store/ts/repo_map/visualize/client/app.ts:27` |
| [`StoreChange`](#interface-StoreChange) | type | ×0 | ×0 | A change of the store's inputs: what the shell observed or loaded. | `packages/memory-store/ts/repo_map/visualize/client/app.ts:79-84` |
| [`Theme`](#interface-Theme) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:29` |
| [`Transition`](#interface-Transition) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:86-89` |
| [`transition`](#interface-transition) | function | ×0 | ×0 | The state after `change` and the events it produces; an unchanged state produces none. | `packages/memory-store/ts/repo_map/visualize/client/app.ts:92-107` |

<a id="interface-ExplorerApp"></a>

**`ExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:60-74` · interface · ×6 files · ×11 uses

```ts
export interface ExplorerApp
```

<a id="interface-ExplorerEvent"></a>

**`ExplorerEvent`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:45-58` · type · ×5 files · ×5 uses

```ts
export type ExplorerEvent
```

<a id="interface-createExplorerApp"></a>

**`createExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-250` · function · ×1 files · ×1 uses

```ts
export function createExplorerApp(): ExplorerApp
```

<a id="interface-ExplorerState"></a>

**`ExplorerState`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:31-43` · interface · ×0 files · ×0 uses

```ts
export interface ExplorerState
```

<a id="interface-SelectionSource"></a>

**`SelectionSource`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:27` · type · ×0 files · ×0 uses

```ts
export type SelectionSource
```

Who changed the selection. The canvas keeps its camera for "canvas" and moves it to the node for every other source.

<a id="interface-StoreChange"></a>

**`StoreChange`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:79-84` · type · ×0 files · ×0 uses

```ts
export type StoreChange
```

A change of the store's inputs: what the shell observed or loaded.

<a id="interface-Theme"></a>

**`Theme`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:29` · type · ×0 files · ×0 uses

```ts
export type Theme
```

<a id="interface-Transition"></a>

**`Transition`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:86-89` · interface · ×0 files · ×0 uses

```ts
export interface Transition
```

<a id="interface-transition"></a>

**`transition`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:92-107` · function · ×0 files · ×0 uses

```ts
export function transition(state: ExplorerState, change: StoreChange): Transition
```

The state after `change` and the events it produces; an unchanged state produces none.
