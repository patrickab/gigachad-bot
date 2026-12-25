# `src/c4/workspace.ts`

Loads a diagram workspace from in-memory sources and links each element and view to its place in the source.

The model LikeC4 computes says what exists, the syntax tree says where it is written. Editing planners need both, so a workspace indexes them against each other once after parsing. One is opened for each edit request and for each model request the server cannot answer from its cache or a running render, and again after each edit in a batch that changes source text.

Consumes:
- Source texts by workspace-relative path; nothing is read from disk
- LikeC4's parser, computed and laid-out models, and its source locations

Provides:
- Lookup from an element, relation or view id to its syntax node, and from an element node back to its name
- Parse errors with workspace-relative file and zero-based line
- Which views the UI may edit

Invariants:
- Whoever opens a workspace disposes it
- A view is editable only when its rules are plain element includes and excludes or auto-layout, and it extends no other view

State:
- The computed model and the node indexes, kept for the life of the instance and never refreshed: an edit needs a new workspace

Facts:
- Sources load under a virtual `/workspace/` folder whose prefix is stripped from every reported path
- When a view name is declared twice, the first declaration wins
- LikeC4's location lands on a leaf inside a declaration, so lookups climb to the enclosing node

## Directory

- [`src/c4/`](../c4.md)

## Imports

- [`src/c4/ast.ts`](ast.ts.md)
- [`src/c4/fqn.ts`](fqn.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/context.ts`](ops/context.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/ops/plan-delete.ts`](ops/plan-delete.ts.md)
- [`src/c4/ops/plan-views.ts`](ops/plan-views.ts.md)
- [`src/c4/ops/text.ts`](ops/text.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Workspace`](#interface-Workspace) | class | ×6 | ×18 | One parsed workspace: LikeC4's model plus the syntax-tree nodes `ops/` edits. Dispose when done. | `src/c4/workspace.ts:25-163` |
| [`Sources`](#interface-Sources) | type | ×5 | ×9 |  | `src/c4/workspace.ts:10` |
| [`WorkspaceError`](#interface-WorkspaceError) | interface | ×1 | ×1 |  | `src/c4/workspace.ts:12-17` |

<a id="interface-Workspace"></a>

**`Workspace`** · `src/c4/workspace.ts:25-163` · class · ×6 files · ×18 uses

```ts
export class Workspace
```

One parsed workspace: LikeC4's model plus the syntax-tree nodes `ops/` edits. Dispose when done.

<a id="interface-Sources"></a>

**`Sources`** · `src/c4/workspace.ts:10` · type · ×5 files · ×9 uses

```ts
export type Sources
```

<a id="interface-WorkspaceError"></a>

**`WorkspaceError`** · `src/c4/workspace.ts:12-17` · interface · ×1 files · ×1 uses

```ts
export interface WorkspaceError
```
