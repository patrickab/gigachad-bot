# `genai-host/src/tools/edits.ts`

Exact text replacements by which an agent changes a text it wrote before (`plot.ts`, `widget.ts`) instead of sending it…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EDITS_SCHEMA`](#interface-EDITS_SCHEMA) | constant | ×2 | ×3 |  | `genai-host/src/tools/edits.ts:12-16` |
| [`EditRefused`](#interface-EditRefused) | class | ×2 | ×2 | Its message is the answer the agent repairs its call from. | `genai-host/src/tools/edits.ts:10` |
| [`applyEdits`](#interface-applyEdits) | function | ×2 | ×2 | `text` with every edit applied in order. | `genai-host/src/tools/edits.ts:52-62` |
| [`readEdits`](#interface-readEdits) | function | ×2 | ×2 |  | `genai-host/src/tools/edits.ts:32-39` |
| [`hasEdits`](#interface-hasEdits) | function | ×1 | ×1 | False for no value, also for an empty list: some models fill every field of a call. | `genai-host/src/tools/edits.ts:26-30` |
| [`Edit`](#interface-Edit) | type | ×0 | ×0 |  | `genai-host/src/tools/edits.ts:7` |

<a id="interface-EDITS_SCHEMA"></a>

**`EDITS_SCHEMA`** · `genai-host/src/tools/edits.ts:12-16` · constant · ×2 files · ×3 uses

```ts
export const EDITS_SCHEMA
```

<a id="interface-EditRefused"></a>

**`EditRefused`** · `genai-host/src/tools/edits.ts:10` · class · ×2 files · ×2 uses

```ts
export class EditRefused extends Error
```

Its message is the answer the agent repairs its call from.

<a id="interface-applyEdits"></a>

**`applyEdits`** · `genai-host/src/tools/edits.ts:52-62` · function · ×2 files · ×2 uses

```ts
export function applyEdits(text: string, edits: readonly Edit[]): string
```

`text` with every edit applied in order.

<a id="interface-readEdits"></a>

**`readEdits`** · `genai-host/src/tools/edits.ts:32-39` · function · ×2 files · ×2 uses

```ts
export function readEdits(value: unknown): Edit[]
```

<a id="interface-hasEdits"></a>

**`hasEdits`** · `genai-host/src/tools/edits.ts:26-30` · function · ×1 files · ×1 uses

```ts
export function hasEdits(value: unknown): boolean
```

False for no value, also for an empty list: some models fill every field of a call.

<a id="interface-Edit"></a>

**`Edit`** · `genai-host/src/tools/edits.ts:7` · type · ×0 files · ×0 uses

```ts
export type Edit
```
