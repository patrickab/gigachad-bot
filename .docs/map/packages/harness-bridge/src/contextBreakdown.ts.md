# `packages/harness-bridge/src/contextBreakdown.ts`

The one mapping of a session's used tokens onto the parts of a context breakdown (`contextBreakdown`, capability…

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/tools/listTools.ts`](tools/listTools.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/contextEdits.ts`](pi/contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](pi/service/contextUsage.ts.md)
- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](t3/contextBreakdown.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONTEXT_USAGE_WIDGET_KEY`](#interface-CONTEXT_USAGE_WIDGET_KEY) | constant | ×2 | ×2 | The widget key of Pi's context-usage extension. | `packages/harness-bridge/src/contextBreakdown.ts:57` |
| [`PiContextReport`](#interface-PiContextReport) | type | ×2 | ×2 | What Pi's context-usage widget reports for the contract's parts; `null`: the category is not in the widget. | `packages/harness-bridge/src/contextBreakdown.ts:78-92` |
| [`breakdownOf`](#interface-breakdownOf) | function | ×2 | ×3 | The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them. | `packages/harness-bridge/src/contextBreakdown.ts:103-109` |
| [`readPiContextUsage`](#interface-readPiContextUsage) | function | ×2 | ×2 | The report in a `context_usage` widget's `{ lines }`; `null` for anything not shaped as the extension writes it. | `packages/harness-bridge/src/contextBreakdown.ts:141-166` |
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×1 | ×1 | Rule of thumb converting characters to estimated tokens. | `packages/harness-bridge/src/contextBreakdown.ts:44` |
| [`KnownSizes`](#interface-KnownSizes) | type | ×1 | ×1 | Sizes the adapter knows beyond the definition's text: measured built-in tools and the MCP servers' listed tools. | `packages/harness-bridge/src/contextBreakdown.ts:65-69` |
| [`SizedDefinition`](#interface-SizedDefinition) | type | ×1 | ×2 | A definition as the breakdown sizes it: each context file as the block the agent gets. | `packages/harness-bridge/src/contextBreakdown.ts:60-62` |

<a id="interface-CONTEXT_USAGE_WIDGET_KEY"></a>

**`CONTEXT_USAGE_WIDGET_KEY`** · `packages/harness-bridge/src/contextBreakdown.ts:57` · constant · ×2 files · ×2 uses

```ts
export const CONTEXT_USAGE_WIDGET_KEY
```

The widget key of Pi's context-usage extension.

<a id="interface-PiContextReport"></a>

**`PiContextReport`** · `packages/harness-bridge/src/contextBreakdown.ts:78-92` · type · ×2 files · ×2 uses

```ts
export type PiContextReport
```

What Pi's context-usage widget reports for the contract's parts; `null`: the category is not in the widget.

<a id="interface-breakdownOf"></a>

**`breakdownOf`** · `packages/harness-bridge/src/contextBreakdown.ts:103-109` · function · ×2 files · ×3 uses

```ts
export function breakdownOf(
  usage: ContextUsage,
  definition: SizedDefinition,
  report: PiContextReport | null,
  transcriptItems: readonly TranscriptItem[],
  sizes?: KnownSizes,
): ContextBreakdown
```

The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them.

<a id="interface-readPiContextUsage"></a>

**`readPiContextUsage`** · `packages/harness-bridge/src/contextBreakdown.ts:141-166` · function · ×2 files · ×2 uses

```ts
export function readPiContextUsage(widgetOutput: Json | undefined): PiContextReport | null
```

The report in a `context_usage` widget's `{ lines }`; `null` for anything not shaped as the extension writes it.

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `packages/harness-bridge/src/contextBreakdown.ts:44` · constant · ×1 files · ×1 uses

```ts
export const CHARACTERS_PER_TOKEN
```

Rule of thumb converting characters to estimated tokens.

<a id="interface-KnownSizes"></a>

**`KnownSizes`** · `packages/harness-bridge/src/contextBreakdown.ts:65-69` · type · ×1 files · ×1 uses

```ts
export type KnownSizes
```

Sizes the adapter knows beyond the definition's text: measured built-in tools and the MCP servers' listed tools.

<a id="interface-SizedDefinition"></a>

**`SizedDefinition`** · `packages/harness-bridge/src/contextBreakdown.ts:60-62` · type · ×1 files · ×2 uses

```ts
export type SizedDefinition
```

A definition as the breakdown sizes it: each context file as the block the agent gets.
