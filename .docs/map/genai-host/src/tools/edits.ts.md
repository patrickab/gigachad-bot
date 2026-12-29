# `genai-host/src/tools/edits.ts`

Applies an agent's exact text replacements to a text it wrote earlier, so it need not send the whole text again.

Used by the tools whose text an agent revises, the plot and widget tools. A refused edit answers with a message meant for the agent to repair its call from.

Provides:
- All or nothing: each `old` must occur exactly once, else nothing is changed
- Whole lines that differ only by one consistent indentation shift also match, and `new` is indented like them
- A refusal that names the lines of a repeated match, or shows the closest passage of a missing one
- The input schema of the `edits` argument, read also when a model passes the list as JSON text

Facts:
- Edits apply in order, so a later one sees the result of the earlier ones
- Above 200,000 compared line pairs there is neither the indentation match nor the closest passage, as the search would block the process
- `hasEdits` treats an empty string or list as no edits, because some models fill every field of a call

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
| [`EDITS_SCHEMA`](#interface-EDITS_SCHEMA) | constant | ×2 | ×3 |  | `genai-host/src/tools/edits.ts:9-13` |
| [`EditRefused`](#interface-EditRefused) | class | ×2 | ×2 | Its message is meant for the agent, to repair its call from. | `genai-host/src/tools/edits.ts:7` |
| [`applyEdits`](#interface-applyEdits) | function | ×2 | ×2 | Applies the edits in order, or throws `EditRefused`. Each `old` must occur exactly once; whole lines that differ only… | `genai-host/src/tools/edits.ts:51-61` |
| [`readEdits`](#interface-readEdits) | function | ×2 | ×2 |  | `genai-host/src/tools/edits.ts:28-35` |
| [`hasEdits`](#interface-hasEdits) | function | ×1 | ×1 | False also for an empty value or list: some models fill every field of a call. | `genai-host/src/tools/edits.ts:22-26` |
| [`Edit`](#interface-Edit) | type | ×0 | ×0 |  | `genai-host/src/tools/edits.ts:4` |

<a id="interface-EDITS_SCHEMA"></a>

**`EDITS_SCHEMA`** · `genai-host/src/tools/edits.ts:9-13` · constant · ×2 files · ×3 uses

```ts
export const EDITS_SCHEMA
```

<a id="interface-EditRefused"></a>

**`EditRefused`** · `genai-host/src/tools/edits.ts:7` · class · ×2 files · ×2 uses

```ts
export class EditRefused extends Error
```

Its message is meant for the agent, to repair its call from.

<a id="interface-applyEdits"></a>

**`applyEdits`** · `genai-host/src/tools/edits.ts:51-61` · function · ×2 files · ×2 uses

```ts
export function applyEdits(text: string, edits: readonly Edit[]): string
```

Applies the edits in order, or throws `EditRefused`. Each `old` must occur exactly once; whole lines that differ only
in indentation also match, and `new` is indented like them.

<a id="interface-readEdits"></a>

**`readEdits`** · `genai-host/src/tools/edits.ts:28-35` · function · ×2 files · ×2 uses

```ts
export function readEdits(value: unknown): Edit[]
```

<a id="interface-hasEdits"></a>

**`hasEdits`** · `genai-host/src/tools/edits.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function hasEdits(value: unknown): boolean
```

False also for an empty value or list: some models fill every field of a call.

<a id="interface-Edit"></a>

**`Edit`** · `genai-host/src/tools/edits.ts:4` · type · ×0 files · ×0 uses

```ts
export type Edit
```
