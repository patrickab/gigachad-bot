# `packages/harness-bridge/src/contextBreakdown.ts`

Pure mapping of a session's used tokens onto the parts of a context breakdown for the Pi engine.

Estimates each part from the agent definition and transcript, replaced part by part by what Pi's context-usage widget reports. Pure and engine-neutral: the adapter (src/pi/service/contextUsage.ts) finds the definition, report, usage and items itself.

Consumes:
- AgentDefinition, ContextUsage, TranscriptItem types from the contract

Provides:
- breakdownOf, readPiContextUsage, CHARACTERS_PER_TOKEN, CONTEXT_USAGE_WIDGET_KEY, PiContextReport, SizedDefinition

Invariants:
- conversation = used tokens minus the definition's parts, floored at 0
- Estimates are ceil(characters / 4); an MCP server's estimate is its definition entry as JSON, its tool rows come only from a report

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/contextEdits.ts`](pi/contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](pi/service/contextUsage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×1 | ×1 | Rule of thumb converting characters to estimated tokens. | `packages/harness-bridge/src/contextBreakdown.ts:40` |
| [`CONTEXT_USAGE_WIDGET_KEY`](#interface-CONTEXT_USAGE_WIDGET_KEY) | constant | ×1 | ×1 | The widget key of Pi's context-usage extension. | `packages/harness-bridge/src/contextBreakdown.ts:53` |
| [`PiContextReport`](#interface-PiContextReport) | type | ×1 | ×1 | What Pi's context-usage widget reports for the contract's parts; `null`: the category is not in the widget. | `packages/harness-bridge/src/contextBreakdown.ts:67-81` |
| [`SizedDefinition`](#interface-SizedDefinition) | type | ×1 | ×2 | A definition as the breakdown sizes it: each context file as the block the agent gets. | `packages/harness-bridge/src/contextBreakdown.ts:56-58` |
| [`breakdownOf`](#interface-breakdownOf) | function | ×1 | ×2 | The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them. | `packages/harness-bridge/src/contextBreakdown.ts:92-97` |
| [`readPiContextUsage`](#interface-readPiContextUsage) | function | ×1 | ×1 | The report in a `context_usage` widget's `{ lines }`; `null` for anything not shaped as the extension writes it. | `packages/harness-bridge/src/contextBreakdown.ts:127-152` |

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `packages/harness-bridge/src/contextBreakdown.ts:40` · constant · ×1 files · ×1 uses

```ts
export const CHARACTERS_PER_TOKEN
```

Rule of thumb converting characters to estimated tokens.

<a id="interface-CONTEXT_USAGE_WIDGET_KEY"></a>

**`CONTEXT_USAGE_WIDGET_KEY`** · `packages/harness-bridge/src/contextBreakdown.ts:53` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_USAGE_WIDGET_KEY
```

The widget key of Pi's context-usage extension.

<a id="interface-PiContextReport"></a>

**`PiContextReport`** · `packages/harness-bridge/src/contextBreakdown.ts:67-81` · type · ×1 files · ×1 uses

```ts
export type PiContextReport
```

What Pi's context-usage widget reports for the contract's parts; `null`: the category is not in the widget.

<a id="interface-SizedDefinition"></a>

**`SizedDefinition`** · `packages/harness-bridge/src/contextBreakdown.ts:56-58` · type · ×1 files · ×2 uses

```ts
export type SizedDefinition
```

A definition as the breakdown sizes it: each context file as the block the agent gets.

<a id="interface-breakdownOf"></a>

**`breakdownOf`** · `packages/harness-bridge/src/contextBreakdown.ts:92-97` · function · ×1 files · ×2 uses

```ts
export function breakdownOf(
  usage: ContextUsage,
  definition: SizedDefinition,
  report: PiContextReport | null,
  transcriptItems: readonly TranscriptItem[],
): ContextBreakdown
```

The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them.

<a id="interface-readPiContextUsage"></a>

**`readPiContextUsage`** · `packages/harness-bridge/src/contextBreakdown.ts:127-152` · function · ×1 files · ×1 uses

```ts
export function readPiContextUsage(widgetOutput: Json | undefined): PiContextReport | null
```

The report in a `context_usage` widget's `{ lines }`; `null` for anything not shaped as the extension writes it.
