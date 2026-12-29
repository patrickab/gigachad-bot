# `src/c4/wire.ts`

Defines the data the diagram service sends and accepts: the model, its views and layouts, and the edit operations.

Provides:
- One definition of the diagram service's answers and requests, shared with the frontend's type check
- The list of edit operations on a diagram's sources, including layout saves

Invariants:
- Types only and no imports: the frontend's type check compiles this file too

Facts:
- A view edge's id is `source->target`, stable across parses unlike LikeC4's hashed edge ids, and it may merge several relations
- Unreadable saved layouts are reported apart from `errors`, which refuse a hand edit of the sources
- Only views made of element includes and excludes are editable

## Directory

- [`src/c4/`](../c4.md)

## Imported by

- [`src/c4/layout.ts`](layout.ts.md)
- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/context.ts`](ops/context.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/ops/plan-delete.ts`](ops/plan-delete.ts.md)
- [`src/c4/ops/plan-views.ts`](ops/plan-views.ts.md)
- [`src/c4/ops/plan.ts`](ops/plan.ts.md)
- [`src/c4/ops/text.ts`](ops/text.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/server.ts`](server.ts.md)
- [`src/c4/workspace.ts`](workspace.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../frontend/lib/domain/architecture.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Operation`](#interface-Operation) | type | ×6 | ×10 |  | `src/c4/wire.ts:106-129` |
| [`Sources`](#interface-Sources) | type | ×6 | ×11 | `.c4` source text by workspace-relative path. | `src/c4/wire.ts:5` |
| [`ViewPayload`](#interface-ViewPayload) | interface | ×5 | ×8 |  | `src/c4/wire.ts:49-62` |
| [`ElementPayload`](#interface-ElementPayload) | interface | ×4 | ×4 |  | `src/c4/wire.ts:14-23` |
| [`NodePayload`](#interface-NodePayload) | interface | ×4 | ×3 |  | `src/c4/wire.ts:25-36` |
| [`TreeEntry`](#interface-TreeEntry) | interface | ×4 | ×6 | How the UI lists a source file, by what it declares, never by its name. | `src/c4/wire.ts:71-78` |
| [`ModelPayload`](#interface-ModelPayload) | interface | ×3 | ×3 |  | `src/c4/wire.ts:88-96` |
| [`UnreadableLayout`](#interface-UnreadableLayout) | interface | ×2 | ×5 | A saved layout file whose positions cannot be used: its view is laid out automatically and takes none. | `src/c4/wire.ts:81-86` |
| [`NodePin`](#interface-NodePin) | interface | ×1 | ×1 | A saved node position; a size left out keeps LikeC4's. | `src/c4/wire.ts:99-104` |
| [`WorkspaceError`](#interface-WorkspaceError) | interface | ×1 | ×1 |  | `src/c4/wire.ts:7-12` |
| [`EdgePayload`](#interface-EdgePayload) | interface | ×0 | ×0 |  | `src/c4/wire.ts:38-47` |

<a id="interface-Operation"></a>

**`Operation`** · `src/c4/wire.ts:106-129` · type · ×6 files · ×10 uses

```ts
export type Operation
```

<a id="interface-Sources"></a>

**`Sources`** · `src/c4/wire.ts:5` · type · ×6 files · ×11 uses

```ts
export type Sources
```

`.c4` source text by workspace-relative path.

<a id="interface-ViewPayload"></a>

**`ViewPayload`** · `src/c4/wire.ts:49-62` · interface · ×5 files · ×8 uses

```ts
export interface ViewPayload
```

<a id="interface-ElementPayload"></a>

**`ElementPayload`** · `src/c4/wire.ts:14-23` · interface · ×4 files · ×4 uses

```ts
export interface ElementPayload
```

<a id="interface-NodePayload"></a>

**`NodePayload`** · `src/c4/wire.ts:25-36` · interface · ×4 files · ×3 uses

```ts
export interface NodePayload
```

<a id="interface-TreeEntry"></a>

**`TreeEntry`** · `src/c4/wire.ts:71-78` · interface · ×4 files · ×6 uses

```ts
export interface TreeEntry
```

How the UI lists a source file, by what it declares, never by its name.
- system: one top-level element
- module: one element nested in another file's
- view: only views
- file: anything else

<a id="interface-ModelPayload"></a>

**`ModelPayload`** · `src/c4/wire.ts:88-96` · interface · ×3 files · ×3 uses

```ts
export interface ModelPayload
```

<a id="interface-UnreadableLayout"></a>

**`UnreadableLayout`** · `src/c4/wire.ts:81-86` · interface · ×2 files · ×5 uses

```ts
export interface UnreadableLayout
```

A saved layout file whose positions cannot be used: its view is laid out automatically and takes none.

<a id="interface-NodePin"></a>

**`NodePin`** · `src/c4/wire.ts:99-104` · interface · ×1 files · ×1 uses

```ts
export interface NodePin
```

A saved node position; a size left out keeps LikeC4's.

<a id="interface-WorkspaceError"></a>

**`WorkspaceError`** · `src/c4/wire.ts:7-12` · interface · ×1 files · ×1 uses

```ts
export interface WorkspaceError
```

<a id="interface-EdgePayload"></a>

**`EdgePayload`** · `src/c4/wire.ts:38-47` · interface · ×0 files · ×0 uses

```ts
export interface EdgePayload
```
