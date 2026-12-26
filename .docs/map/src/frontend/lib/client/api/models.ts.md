# `src/frontend/lib/client/api/models.ts`

Backend calls for the model catalogue, model settings and the system prompts.

Consumes:
- Backend routes under `/api/models`, `/api/prompts` and `/api/prompt-order`

Provides:
- Models, their reasoning levels, providers, tab order and defaults
- Prompts resolved for use, raw for editing, and their building blocks and order

Facts:
- Saving providers sends them as a map keyed by label, so two providers with one label collapse into one
- Saving a model setting answers the whole new model catalogue
- The resolved prompts and a prompt's raw text are different routes: an editor needs the raw one
- Saving a prompt overwrites, creating one is refused with 409 when its slug is taken

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchModels`](#interface-fetchModels) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/models.ts:6-8` |
| [`fetchPiCatalog`](#interface-fetchPiCatalog) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/models.ts:25-27` |
| [`fetchPrompts`](#interface-fetchPrompts) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/models.ts:33-36` |
| [`createPrompt`](#interface-createPrompt) | function | ×1 | ×1 | Store the new prompt `slug`, rejected with 409 when the slug is taken. | `src/frontend/lib/client/api/models.ts:51-53` |
| [`deletePrompt`](#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:60-63` |
| [`fetchPromptBlocks`](#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:42-44` |
| [`fetchPromptList`](#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:38-40` |
| [`fetchPromptRaw`](#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:46-48` |
| [`fetchReasoningLevels`](#interface-fetchReasoningLevels) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:10-12` |
| [`saveModelDefaults`](#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:29-31` |
| [`saveModelProviders`](#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:14-19` |
| [`saveModelTabOrder`](#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:21-23` |
| [`savePrompt`](#interface-savePrompt) | function | ×1 | ×1 | Save the prompt `slug`, over the stored one when it exists. | `src/frontend/lib/client/api/models.ts:56-58` |
| [`savePromptOrder`](#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:65-67` |

<a id="interface-fetchModels"></a>

**`fetchModels`** · `src/frontend/lib/client/api/models.ts:6-8` · function · ×2 files · ×2 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

<a id="interface-fetchPiCatalog"></a>

**`fetchPiCatalog`** · `src/frontend/lib/client/api/models.ts:25-27` · function · ×2 files · ×3 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

<a id="interface-fetchPrompts"></a>

**`fetchPrompts`** · `src/frontend/lib/client/api/models.ts:33-36` · function · ×2 files · ×2 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

<a id="interface-createPrompt"></a>

**`createPrompt`** · `src/frontend/lib/client/api/models.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Store the new prompt `slug`, rejected with 409 when the slug is taken.

<a id="interface-deletePrompt"></a>

**`deletePrompt`** · `src/frontend/lib/client/api/models.ts:60-63` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

<a id="interface-fetchPromptBlocks"></a>

**`fetchPromptBlocks`** · `src/frontend/lib/client/api/models.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

<a id="interface-fetchPromptList"></a>

**`fetchPromptList`** · `src/frontend/lib/client/api/models.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

<a id="interface-fetchPromptRaw"></a>

**`fetchPromptRaw`** · `src/frontend/lib/client/api/models.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

<a id="interface-fetchReasoningLevels"></a>

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/models.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function fetchReasoningLevels(model: string, signal?: AbortSignal): Promise<ReasoningLevels>
```

<a id="interface-saveModelDefaults"></a>

**`saveModelDefaults`** · `src/frontend/lib/client/api/models.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

<a id="interface-saveModelProviders"></a>

**`saveModelProviders`** · `src/frontend/lib/client/api/models.ts:14-19` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

<a id="interface-saveModelTabOrder"></a>

**`saveModelTabOrder`** · `src/frontend/lib/client/api/models.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

<a id="interface-savePrompt"></a>

**`savePrompt`** · `src/frontend/lib/client/api/models.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Save the prompt `slug`, over the stored one when it exists.

<a id="interface-savePromptOrder"></a>

**`savePromptOrder`** · `src/frontend/lib/client/api/models.ts:65-67` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```
