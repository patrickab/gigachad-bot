# `src/frontend/features/editor/architecture/useArchitectureView.ts`

A `.c4` file's view of the project's shared architecture workspace, and the ordered, server-validated writes to it.

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureLabelWidth.ts`](architectureLabelWidth.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Mutate`](#interface-Mutate) | type | ×1 | ×1 |  | `src/frontend/features/editor/architecture/useArchitectureView.ts:11` |
| [`useArchitectureView`](#interface-useArchitectureView) | function | ×1 | ×1 | A `.c4` file of a project's architecture, drawn through the view it opens in: a system's own `view x of x`, its… | `src/frontend/features/editor/architecture/useArchitectureView.ts:21-129` |

<a id="interface-Mutate"></a>

**`Mutate`** · `src/frontend/features/editor/architecture/useArchitectureView.ts:11` · type · ×1 files · ×1 uses

```ts
export type Mutate
```

<a id="interface-useArchitectureView"></a>

**`useArchitectureView`** · `src/frontend/features/editor/architecture/useArchitectureView.ts:21-129` · function · ×1 files · ×1 uses

```ts
export function useArchitectureView(slug: string, file: string)
```

A `.c4` file of a project's architecture, drawn through the view it opens
in: a system's own `view x of x`, its system's view for a module, or a
saved view. Every window of a project shows its one shared workspace. The project's writes, from all its windows, run one at a time in order; each
write is validated by the server against the model as it is then, so a
stale edit is refused with a reason instead of overwriting newer work.
