# `packages/agent-factory/scripts/generate-models.ts`

Generates the Python models and the published TypeScript types from the schemas of the `answer-schemas.ts` files and of…

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`joinSources`](#interface-joinSources) | function | ×0 | ×0 | One list out of the lists of several sources; `taken` holds the names seen so far with their source. | `packages/agent-factory/scripts/generate-models.ts:351-362` |
| [`readModels`](#interface-readModels) | function | ×0 | ×0 | The models of the schemas `listed`, each after those it uses, except where they use each other; `place` names the list… | `packages/agent-factory/scripts/generate-models.ts:82-142` |
| [`renderPython`](#interface-renderPython) | function | ×0 | ×0 | The source text of `module` with a class or alias per model. | `packages/agent-factory/scripts/generate-models.ts:277-298` |
| [`renderTypeScript`](#interface-renderTypeScript) | function | ×0 | ×0 | The source text of the published types: a module without imports. | `packages/agent-factory/scripts/generate-models.ts:343-346` |

<a id="interface-joinSources"></a>

**`joinSources`** · `packages/agent-factory/scripts/generate-models.ts:351-362` · function · ×0 files · ×0 uses

```ts
export function joinSources(sources: { path: string; models: Schemas }[], taken: Map<string, string>): Schemas
```

One list out of the lists of several sources; `taken` holds the names seen so far with their source.

<a id="interface-readModels"></a>

**`readModels`** · `packages/agent-factory/scripts/generate-models.ts:82-142` · function · ×0 files · ×0 uses

```ts
export function readModels(listed: Schemas, place: string): Model[]
```

The models of the schemas `listed`, each after those it uses, except where they use each other; `place` names the list in errors.

<a id="interface-renderPython"></a>

**`renderPython`** · `packages/agent-factory/scripts/generate-models.ts:277-298` · function · ×0 files · ×0 uses

```ts
export function renderPython(models: Model[], module: PythonModule): string
```

The source text of `module` with a class or alias per model.

<a id="interface-renderTypeScript"></a>

**`renderTypeScript`** · `packages/agent-factory/scripts/generate-models.ts:343-346` · function · ×0 files · ×0 uses

```ts
export function renderTypeScript(models: Model[]): string
```

The source text of the published types: a module without imports.
