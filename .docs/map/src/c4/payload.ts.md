# `src/c4/payload.ts`

Turns a parsed diagram workspace into the JSON the backend and UI use to draw views and list files.

The diagram service's answers to a model request and to a batch of edits carry this shape: parse errors, element kinds, elements, drawn views and a file tree. It also produces the snapshot files that keep hand-arranged positions stored.

Consumes:
- The parsed workspace with its laid-out LikeC4 model
- Saved positions per view, applied before node coordinates are reported

Provides:
- The model JSON the backend passes on and the UI draws
- A snapshot file for each pinned view that still exists; views that vanished get none
- The role of each source file (system, module, view or plain file) and the view a window opens for it

Invariants:
- A file's role follows from what it declares, never from its name
- Connection ids are `source->target`, stable across parses, unlike LikeC4's hashed edge ids

Facts:
- Only element views are reported; other LikeC4 view types are skipped
- A module opens its system's view first, a system its own view first
- A view's file is null when LikeC4 generated it, such as a default `index`
- An element's file is where it is declared; an `extend` elsewhere does not count

## Directory

- [`src/c4/`](../c4.md)

## Imports

- [`src/c4/fqn.ts`](fqn.ts.md)
- [`src/c4/layout.ts`](layout.ts.md)
- [`src/c4/workspace.ts`](workspace.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderModel`](#interface-renderModel) | function | ×2 | ×2 | The model as the UI draws it, with `pins` applied, plus the snapshot file of every pinned view. | `src/c4/payload.ts:135-162` |
| [`ModelPayload`](#interface-ModelPayload) | interface | ×1 | ×1 |  | `src/c4/payload.ts:71-77` |

<a id="interface-renderModel"></a>

**`renderModel`** · `src/c4/payload.ts:135-162` · function · ×2 files · ×2 uses

```ts
export async function renderModel(ws: Workspace, pins: Pins): Promise<Rendered>
```

The model as the UI draws it, with `pins` applied, plus the snapshot file of every pinned view.

<a id="interface-ModelPayload"></a>

**`ModelPayload`** · `src/c4/payload.ts:71-77` · interface · ×1 files · ×1 uses

```ts
export interface ModelPayload
```
