# `src/c4/ops/plan-files.ts`

Plans new diagram files: a system in its own folder, a module beside it, a saved view, or a file's own view.

Users create systems, modules and views by name; this decides the file, folder and starting text each one gets. The resulting layout is the convention for files created this way; source files added by hand can have any path.

Consumes:
- Existing file paths, element names, view ids and element kinds of the workspace

Provides:
- A system as `<id>/<id>.c4` with its element and a view of it
- A module as a file in its system's folder that extends the system with one container
- A saved view as `views/<id>.c4`, empty at first

Invariants:
- A system never takes the id `views`, which is the folder of saved views
- A new id collides with neither an element or view name nor an existing file

Facts:
- The starting element kinds are written only when the workspace defines none
- When the usual kind (system or container) is not defined, the first defined kind is used instead
- File names are cut assuming every source path ends in `.c4`, which the server checks
- Modules are allowed only under a top-level system

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/ids.ts`](ids.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)

## Imported by

- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`addFileView`](#interface-addFileView) | function | ×1 | ×1 | Gives a file without a view one: a view of its single system, else a list of what it declares. | `src/c4/ops/plan-files.ts:77-85` |
| [`createModule`](#interface-createModule) | function | ×1 | ×1 | A module is a file beside its system's, adding one container to it with `extend`. | `src/c4/ops/plan-files.ts:57-66` |
| [`createSystem`](#interface-createSystem) | function | ×1 | ×1 | A system is a folder, `&lt;id>/&lt;id>.c4`, declaring one system and the view of it. | `src/c4/ops/plan-files.ts:44-54` |
| [`createView`](#interface-createView) | function | ×1 | ×1 | A saved view is its own file, `views/&lt;id>.c4`, and starts empty. | `src/c4/ops/plan-files.ts:69-74` |

<a id="interface-addFileView"></a>

**`addFileView`** · `src/c4/ops/plan-files.ts:77-85` · function · ×1 files · ×1 uses

```ts
export function addFileView(c: PlanContext): Plan
```

Gives a file without a view one: a view of its single system, else a list of what it declares.

<a id="interface-createModule"></a>

**`createModule`** · `src/c4/ops/plan-files.ts:57-66` · function · ×1 files · ×1 uses

```ts
export async function createModule(c: PlanContext, op: Op<'createModule'>): Promise<Plan>
```

A module is a file beside its system's, adding one container to it with `extend`.

<a id="interface-createSystem"></a>

**`createSystem`** · `src/c4/ops/plan-files.ts:44-54` · function · ×1 files · ×1 uses

```ts
export async function createSystem(c: PlanContext, op: Op<'createSystem'>): Promise<Plan>
```

A system is a folder, `<id>/<id>.c4`, declaring one system and the view of it.

<a id="interface-createView"></a>

**`createView`** · `src/c4/ops/plan-files.ts:69-74` · function · ×1 files · ×1 uses

```ts
export function createView(c: PlanContext, op: Op<'createView'>): Plan
```

A saved view is its own file, `views/<id>.c4`, and starts empty.
