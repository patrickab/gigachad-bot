# `packages/agent-factory/src/answer-schemas.ts`

The factory's answers as schemas, one per answer shape: the factory's own code uses their `Static` type.…

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-decisions.ts`](actions/actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/task/gate-progress.ts`](task/gate-progress.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workspaceTargetsSchema`](#interface-workspaceTargetsSchema) | constant | ×2 | ×2 |  | `packages/agent-factory/src/answer-schemas.ts:10-22` |
| [`duePlansSchema`](#interface-duePlansSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:183` |
| [`gateProgressSchema`](#interface-gateProgressSchema) | constant | ×1 | ×1 | The file `gate-progress/&lt;id>.json` in the factory home (contract gate-progress). | `packages/agent-factory/src/answer-schemas.ts:161-172` |
| [`gateTestsSchema`](#interface-gateTestsSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:152-159` |
| [`listedDecisionsSchema`](#interface-listedDecisionsSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:211` |
| [`listedTasksSchema`](#interface-listedTasksSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:186` |
| [`registeredRepositoriesSchema`](#interface-registeredRepositoriesSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:176` |
| [`removedTaskSchema`](#interface-removedTaskSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:206` |
| [`taskDiffBaseSchema`](#interface-taskDiffBaseSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:202-204` |
| [`taskLocationSchema`](#interface-taskLocationSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:189-200` |
| [`PUBLISHED_TYPES`](#interface-PUBLISHED_TYPES) | constant | ×0 | ×0 | The published answer types that have a schema, by type name. | `packages/agent-factory/src/answer-schemas.ts:318-343` |
| [`PYTHON_MODELS`](#interface-PYTHON_MODELS) | constant | ×0 | ×0 | What Python code reads, by class name. | `packages/agent-factory/src/answer-schemas.ts:286-315` |

<a id="interface-workspaceTargetsSchema"></a>

**`workspaceTargetsSchema`** · `packages/agent-factory/src/answer-schemas.ts:10-22` · constant · ×2 files · ×2 uses

```ts
export const workspaceTargetsSchema
```

<a id="interface-duePlansSchema"></a>

**`duePlansSchema`** · `packages/agent-factory/src/answer-schemas.ts:183` · constant · ×1 files · ×1 uses

```ts
export const duePlansSchema
```

<a id="interface-gateProgressSchema"></a>

**`gateProgressSchema`** · `packages/agent-factory/src/answer-schemas.ts:161-172` · constant · ×1 files · ×1 uses

```ts
export const gateProgressSchema
```

The file `gate-progress/<id>.json` in the factory home (contract gate-progress).

<a id="interface-gateTestsSchema"></a>

**`gateTestsSchema`** · `packages/agent-factory/src/answer-schemas.ts:152-159` · constant · ×1 files · ×1 uses

```ts
export const gateTestsSchema
```

<a id="interface-listedDecisionsSchema"></a>

**`listedDecisionsSchema`** · `packages/agent-factory/src/answer-schemas.ts:211` · constant · ×1 files · ×1 uses

```ts
export const listedDecisionsSchema
```

<a id="interface-listedTasksSchema"></a>

**`listedTasksSchema`** · `packages/agent-factory/src/answer-schemas.ts:186` · constant · ×1 files · ×1 uses

```ts
export const listedTasksSchema
```

<a id="interface-registeredRepositoriesSchema"></a>

**`registeredRepositoriesSchema`** · `packages/agent-factory/src/answer-schemas.ts:176` · constant · ×1 files · ×1 uses

```ts
export const registeredRepositoriesSchema
```

<a id="interface-removedTaskSchema"></a>

**`removedTaskSchema`** · `packages/agent-factory/src/answer-schemas.ts:206` · constant · ×1 files · ×1 uses

```ts
export const removedTaskSchema
```

<a id="interface-taskDiffBaseSchema"></a>

**`taskDiffBaseSchema`** · `packages/agent-factory/src/answer-schemas.ts:202-204` · constant · ×1 files · ×1 uses

```ts
export const taskDiffBaseSchema
```

<a id="interface-taskLocationSchema"></a>

**`taskLocationSchema`** · `packages/agent-factory/src/answer-schemas.ts:189-200` · constant · ×1 files · ×1 uses

```ts
export const taskLocationSchema
```

<a id="interface-PUBLISHED_TYPES"></a>

**`PUBLISHED_TYPES`** · `packages/agent-factory/src/answer-schemas.ts:318-343` · constant · ×0 files · ×0 uses

```ts
export const PUBLISHED_TYPES: { readonly [typeName: string]: Schema }
```

The published answer types that have a schema, by type name.

<a id="interface-PYTHON_MODELS"></a>

**`PYTHON_MODELS`** · `packages/agent-factory/src/answer-schemas.ts:286-315` · constant · ×0 files · ×0 uses

```ts
export const PYTHON_MODELS: { readonly [className: string]: Schema }
```

What Python code reads, by class name.
