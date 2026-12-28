# `src/c4/payload.ts`

Turns a parsed diagram workspace into the JSON the backend and UI use to draw views and list files.

The diagram service's answers to a model request and to a batch of edits carry this shape: parse errors, unreadable layout files, element kinds, elements, drawn views and a file tree. It also produces the snapshot files that keep hand-arranged positions stored.

Consumes:
- The parsed workspace with its laid-out LikeC4 model
- The saved layouts: stored files, the pins applied before node coordinates are reported, and the unreadable files

Provides:
- The model JSON the backend passes on and the UI draws
- The snapshot files to store: written anew for each drawn view that has pins, kept unchanged for the others
- The role of each source file (system, module, view or plain file) and the view a window opens for it

Invariants:
- A file's role follows from what it declares, never from its name
- Connection ids are `source->target`, stable across parses, unlike LikeC4's hashed edge ids

Facts:
- Only element views are reported; other LikeC4 view types are skipped
- A stored layout file of a view is dropped only when the model has no errors and no longer holds the view, since an error may hide it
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
| [`renderModel`](#interface-renderModel) | function | ×2 | ×2 | Layout files are written anew for every pinned view drawn and kept unchanged for the others. | `src/c4/payload.ts:149-177` |
| [`ModelPayload`](#interface-ModelPayload) | interface | ×1 | ×1 |  | `src/c4/payload.ts:73-81` |

<a id="interface-renderModel"></a>

**`renderModel`** · `src/c4/payload.ts:149-177` · function · ×2 files · ×2 uses

```ts
export async function renderModel(ws: Workspace, { files, pins, unreadable }: SavedLayouts): Promise<Rendered>
```

Layout files are written anew for every pinned view drawn and kept unchanged for the others.

<a id="interface-ModelPayload"></a>

**`ModelPayload`** · `src/c4/payload.ts:73-81` · interface · ×1 files · ×1 uses

```ts
export interface ModelPayload
```
