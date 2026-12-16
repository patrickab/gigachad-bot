# `src/c4/payload.ts`

Projects a parsed workspace into the plain JSON the backend and UI consume.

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
