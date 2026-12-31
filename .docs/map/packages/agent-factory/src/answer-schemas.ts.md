# `packages/agent-factory/src/answer-schemas.ts`

Schemas of those factory answers that Python code or generated types need, the source both are generated from

The backend is written in Python and clients must type-check the factory's answers without the factory's code, so these shapes are written once as schemas. A sync script generates the backend's Python models and `generated-answers.ts` from two name lists at the end of the file. It covers part of the answers only, among them workspaces, the work graph of a brainstorm and gate progress; `answers.ts` types the others by hand.

Consumes:
- The finding, earlier-finding, ruling, severity and `reads` schemas of `agent-definitions/contracts`
- The schema builders of `harness-bridge/schema`
- The list of workspace actions in `answers.ts`

Provides:
- `PYTHON_MODELS`: the schemas the sync script turns into Python models, by class name
- `PUBLISHED_TYPES`: the schemas it turns into published TypeScript types, by type name
- The shape of `gate-progress/<id>.json` in the factory home, which says how far a landing's or full run's gates are
- For registered repositories, due plans, listed tasks, a task's location and diff base, removed tasks and decisions: only the fields the backend reads

Invariants:
- After a change `scripts/sync-factory-answers.sh` is rerun, so the Python models and `generated-answers.ts` match
- A type reaches Python or clients only when it is listed in `PYTHON_MODELS` or `PUBLISHED_TYPES`

Facts:
- The Python read models are narrower than the published view: the read workspace lacks owner, base, actions and cost, and the read sync answer holds only the conflict
- No Python code reads the work graph: it is in `PUBLISHED_TYPES` only
- A workspace view's `releasesAt` is always null and `lastActiveAt` always `createdAt`: removing a path would raise the answer's version, which an older client refuses
- Many fields are optional only so that answers of older releases still fit
- The schema descriptions become the comments of the generated types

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
| [`duePlansSchema`](#interface-duePlansSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:186` |
| [`gateProgressSchema`](#interface-gateProgressSchema) | constant | ×1 | ×1 | The file `gate-progress/&lt;id>.json` in the factory home (contract gate-progress). | `packages/agent-factory/src/answer-schemas.ts:161-172` |
| [`gateTestsSchema`](#interface-gateTestsSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:152-159` |
| [`listedDecisionsSchema`](#interface-listedDecisionsSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:214` |
| [`listedTasksSchema`](#interface-listedTasksSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:189` |
| [`registeredRepositoriesSchema`](#interface-registeredRepositoriesSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:176-179` |
| [`removedTaskSchema`](#interface-removedTaskSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:209` |
| [`taskDiffBaseSchema`](#interface-taskDiffBaseSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:205-207` |
| [`taskLocationSchema`](#interface-taskLocationSchema) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answer-schemas.ts:192-203` |
| [`PUBLISHED_TYPES`](#interface-PUBLISHED_TYPES) | constant | ×0 | ×0 | The published answer types that have a schema, by type name. | `packages/agent-factory/src/answer-schemas.ts:321-348` |
| [`PYTHON_MODELS`](#interface-PYTHON_MODELS) | constant | ×0 | ×0 | What Python code reads, by class name. | `packages/agent-factory/src/answer-schemas.ts:289-318` |

<a id="interface-workspaceTargetsSchema"></a>

**`workspaceTargetsSchema`** · `packages/agent-factory/src/answer-schemas.ts:10-22` · constant · ×2 files · ×2 uses

```ts
export const workspaceTargetsSchema
```

<a id="interface-duePlansSchema"></a>

**`duePlansSchema`** · `packages/agent-factory/src/answer-schemas.ts:186` · constant · ×1 files · ×1 uses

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

**`listedDecisionsSchema`** · `packages/agent-factory/src/answer-schemas.ts:214` · constant · ×1 files · ×1 uses

```ts
export const listedDecisionsSchema
```

<a id="interface-listedTasksSchema"></a>

**`listedTasksSchema`** · `packages/agent-factory/src/answer-schemas.ts:189` · constant · ×1 files · ×1 uses

```ts
export const listedTasksSchema
```

<a id="interface-registeredRepositoriesSchema"></a>

**`registeredRepositoriesSchema`** · `packages/agent-factory/src/answer-schemas.ts:176-179` · constant · ×1 files · ×1 uses

```ts
export const registeredRepositoriesSchema
```

<a id="interface-removedTaskSchema"></a>

**`removedTaskSchema`** · `packages/agent-factory/src/answer-schemas.ts:209` · constant · ×1 files · ×1 uses

```ts
export const removedTaskSchema
```

<a id="interface-taskDiffBaseSchema"></a>

**`taskDiffBaseSchema`** · `packages/agent-factory/src/answer-schemas.ts:205-207` · constant · ×1 files · ×1 uses

```ts
export const taskDiffBaseSchema
```

<a id="interface-taskLocationSchema"></a>

**`taskLocationSchema`** · `packages/agent-factory/src/answer-schemas.ts:192-203` · constant · ×1 files · ×1 uses

```ts
export const taskLocationSchema
```

<a id="interface-PUBLISHED_TYPES"></a>

**`PUBLISHED_TYPES`** · `packages/agent-factory/src/answer-schemas.ts:321-348` · constant · ×0 files · ×0 uses

```ts
export const PUBLISHED_TYPES: { readonly [typeName: string]: Schema }
```

The published answer types that have a schema, by type name.

<a id="interface-PYTHON_MODELS"></a>

**`PYTHON_MODELS`** · `packages/agent-factory/src/answer-schemas.ts:289-318` · constant · ×0 files · ×0 uses

```ts
export const PYTHON_MODELS: { readonly [className: string]: Schema }
```

What Python code reads, by class name.
