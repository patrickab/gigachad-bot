# `src/frontend/lib/backend/api/models.ts`

Model catalog, model settings and prompt routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fetchPiCatalog`](#interface-fetchPiCatalog) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/models.ts:26-28` |
| [`fetchModels`](#interface-fetchModels) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:6-8` |
| [`fetchPrompts`](#interface-fetchPrompts) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:34-37` |
| [`deletePrompt`](#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:55-57` |
| [`fetchPromptBlocks`](#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:43-45` |
| [`fetchPromptList`](#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:39-41` |
| [`fetchPromptRaw`](#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:47-49` |
| [`fetchReasoningLevels`](#interface-fetchReasoningLevels) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:10-12` |
| [`saveModelDefaults`](#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:30-32` |
| [`saveModelProviders`](#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:14-20` |
| [`saveModelTabOrder`](#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:22-24` |
| [`savePrompt`](#interface-savePrompt) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/models.ts:51-53` |
| [`savePromptOrder`](#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:59-61` |

<a id="interface-fetchPiCatalog"></a>

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/models.ts:26-28` · function · ×3 files · ×3 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

<a id="interface-fetchModels"></a>

**`fetchModels`** · `src/frontend/lib/backend/api/models.ts:6-8` · function · ×2 files · ×2 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

<a id="interface-fetchPrompts"></a>

**`fetchPrompts`** · `src/frontend/lib/backend/api/models.ts:34-37` · function · ×2 files · ×2 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

<a id="interface-deletePrompt"></a>

**`deletePrompt`** · `src/frontend/lib/backend/api/models.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

<a id="interface-fetchPromptBlocks"></a>

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/models.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

<a id="interface-fetchPromptList"></a>

**`fetchPromptList`** · `src/frontend/lib/backend/api/models.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

<a id="interface-fetchPromptRaw"></a>

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/models.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

<a id="interface-fetchReasoningLevels"></a>

**`fetchReasoningLevels`** · `src/frontend/lib/backend/api/models.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function fetchReasoningLevels(model: string, signal?: AbortSignal): Promise<ReasoningLevels>
```

<a id="interface-saveModelDefaults"></a>

**`saveModelDefaults`** · `src/frontend/lib/backend/api/models.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

<a id="interface-saveModelProviders"></a>

**`saveModelProviders`** · `src/frontend/lib/backend/api/models.ts:14-20` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

<a id="interface-saveModelTabOrder"></a>

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/models.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

<a id="interface-savePrompt"></a>

**`savePrompt`** · `src/frontend/lib/backend/api/models.ts:51-53` · function · ×1 files · ×2 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

<a id="interface-savePromptOrder"></a>

**`savePromptOrder`** · `src/frontend/lib/backend/api/models.ts:59-61` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```
