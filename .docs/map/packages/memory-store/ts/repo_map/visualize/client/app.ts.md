# `packages/memory-store/ts/repo_map/visualize/client/app.ts`

The explorer's app store (contract explorer-client): state, events, URL fragment navigation, history, title, theme,…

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
| [`createExplorerApp`](#interface-createExplorerApp) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-246` |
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

**`createExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-246` · function · ×1 files · ×1 uses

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
