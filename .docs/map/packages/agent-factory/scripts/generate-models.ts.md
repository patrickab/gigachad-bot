# `packages/agent-factory/scripts/generate-models.ts`

Generates Python models and published TypeScript types from the schemas of agent and service answers.
Entry: Run by `scripts/sync-factory-answers.sh`, or with `--check` to find stale generated files

One schema thereby serves both languages, so no model of an answer is written by hand. The published TypeScript module also carries the contracts' limits that clients check. `scripts/sync-factory-answers.sh` runs it; with `--check` it writes nothing and fails on a stale file.

Consumes:
- The `PYTHON_MODELS` of the factory's and genai-host's `answer-schemas.ts` and of `agents/contracts/index.ts`, and the factory's `PUBLISHED_TYPES`
- The constants of `agents/contracts/index.ts` named in `PUBLISHED_CONSTANTS`, which the factory's `answers.ts` cannot import from the contracts
- The base classes `AnswerModel` and `ContractModel` of `lib.foundation.upstream`

Provides:
- `generated_models.py` in `src/lib/factory_client/` and in `src/lib/model_access/`, and the factory's `src/generated-answers.ts` with types and the published constants
- A failure naming the place of any schema it cannot express in both languages, never a loose type

Invariants:
- Every object, and every recursive schema, used inside another is listed under a PascalCase name
- A model name is unique across the sources of both Python modules
- A new source or Python output is one entry of `PYTHON_MODULES`

Facts:
- A schema keyword outside its known set fails the generation; value bounds such as lengths and patterns are left out of the output, so a limit a client checks goes out as a constant
- Python field names are snake case, with `_` appended to reserved ones; factory models serialize them as such, genai-host models under the source names

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`joinSources`](#interface-joinSources) | function | ×0 | ×0 | One list out of the lists of several sources; `taken` holds the names seen so far with their source. | `packages/agent-factory/scripts/generate-models.ts:356-367` |
| [`readModels`](#interface-readModels) | function | ×0 | ×0 | The models of the schemas `listed`, each after those it uses, except where they use each other; `place` names the list… | `packages/agent-factory/scripts/generate-models.ts:86-146` |
| [`renderPython`](#interface-renderPython) | function | ×0 | ×0 | The source text of `module` with a class or alias per model. | `packages/agent-factory/scripts/generate-models.ts:281-302` |
| [`renderTypeScript`](#interface-renderTypeScript) | function | ×0 | ×0 | The source text of the published types and constants: a module without imports. | `packages/agent-factory/scripts/generate-models.ts:347-351` |

<a id="interface-joinSources"></a>

**`joinSources`** · `packages/agent-factory/scripts/generate-models.ts:356-367` · function · ×0 files · ×0 uses

```ts
export function joinSources(sources: { path: string; models: Schemas }[], taken: Map<string, string>): Schemas
```

One list out of the lists of several sources; `taken` holds the names seen so far with their source.

<a id="interface-readModels"></a>

**`readModels`** · `packages/agent-factory/scripts/generate-models.ts:86-146` · function · ×0 files · ×0 uses

```ts
export function readModels(listed: Schemas, place: string): Model[]
```

The models of the schemas `listed`, each after those it uses, except where they use each other; `place` names the list in errors.

<a id="interface-renderPython"></a>

**`renderPython`** · `packages/agent-factory/scripts/generate-models.ts:281-302` · function · ×0 files · ×0 uses

```ts
export function renderPython(models: Model[], module: PythonModule): string
```

The source text of `module` with a class or alias per model.

<a id="interface-renderTypeScript"></a>

**`renderTypeScript`** · `packages/agent-factory/scripts/generate-models.ts:347-351` · function · ×0 files · ×0 uses

```ts
export function renderTypeScript(models: Model[], constants: Record<string, Literal> = {}): string
```

The source text of the published types and constants: a module without imports.
