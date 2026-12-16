# `src/c4/workspace.ts`

Parses a LikeC4 workspace held in memory and indexes the syntax-tree nodes that ops/ edits surgically; payload.ts…

## Directory

- [`src/c4/`](../c4.md)

## Imports

- [`src/c4/ast.ts`](ast.ts.md)
- [`src/c4/fqn.ts`](fqn.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/context.ts`](ops/context.ts.md)
- [`src/c4/ops/operation.ts`](ops/operation.ts.md)
- [`src/c4/ops/plan-views.ts`](ops/plan-views.ts.md)
- [`src/c4/ops/text.ts`](ops/text.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Workspace`](#interface-Workspace) | class | ×5 | ×16 | One parsed workspace: LikeC4's model plus the syntax-tree nodes `ops/` edits. Dispose when done. | `src/c4/workspace.ts:25-163` |
| [`Sources`](#interface-Sources) | type | ×4 | ×7 |  | `src/c4/workspace.ts:10` |
| [`WorkspaceError`](#interface-WorkspaceError) | interface | ×1 | ×1 |  | `src/c4/workspace.ts:12-17` |

<a id="interface-Workspace"></a>

**`Workspace`** · `src/c4/workspace.ts:25-163` · class · ×5 files · ×16 uses

```ts
export class Workspace
```

One parsed workspace: LikeC4's model plus the syntax-tree nodes `ops/` edits. Dispose when done.

<a id="interface-Sources"></a>

**`Sources`** · `src/c4/workspace.ts:10` · type · ×4 files · ×7 uses

```ts
export type Sources
```

<a id="interface-WorkspaceError"></a>

**`WorkspaceError`** · `src/c4/workspace.ts:12-17` · interface · ×1 files · ×1 uses

```ts
export interface WorkspaceError
```
