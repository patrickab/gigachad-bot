# `packages/harness-bridge/src/contextBreakdown.ts`

Works out what fills an agent's context window: prompt, context files, tools, skills and conversation, in tokens.

Lets a user see where a session's tokens go. It estimates each part from the agent's setup and the transcript, then replaces the estimates with the numbers Pi's context-usage extension reported, where there are any. The Pi engine calls it to answer a context breakdown and gathers all inputs itself.

Consumes:
- The one-line JSON event, type `context_usage` version 1, that Pi's context-usage extension writes into its widget
- The agent definition with each context file already rendered as the block the agent gets
- The session's used tokens and its transcript items

Provides:
- A breakdown in the contract's shape, the count of each part and row marked as estimated or reported; used tokens, window and compaction reserve carry no mark
- The package's rule for converting characters to tokens, 4 characters per token, also used for folded and pruned context
- A reader of the widget that answers `null` when its event, version or categories are malformed, so a bad report falls back to estimates; a malformed compaction reserve is left out and the rest of the report still counts

Invariants:
- `conversation` is the used tokens minus all other parts, never below 0, and counts as estimated when any other part is
- Shares of a split total sum to exactly that total
- Without a definition and without a report there is no breakdown (`null`)

Facts:
- Real Pi reports the context files as one `system` item named `project_instructions`; its tokens are moved out of the system prompt and split over the files by their estimated size
- When the report lists context files by path, that item stays in the system prompt instead
- A tool named `mcp__<server>__<tool>` goes to the longest matching server name of the definition; one matching no server counts as built-in
- Without a definition, server names are cut from tool names at the first `__`, so a server name holding `__` is cut short
- The rows of `conversationParts` are counted on their own and need not add up to `conversation`
- It does no input or output, but it is not free of Pi: it knows the Pi extension's report format
- The estimate of an on-demand MCP server counts its name and description alone, since its tools are not declared from the start; reported tools of the server replace it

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
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×1 | ×1 | Rule of thumb converting characters to estimated tokens. | `packages/harness-bridge/src/contextBreakdown.ts:42` |
| [`CONTEXT_USAGE_WIDGET_KEY`](#interface-CONTEXT_USAGE_WIDGET_KEY) | constant | ×1 | ×1 | The widget key of Pi's context-usage extension. | `packages/harness-bridge/src/contextBreakdown.ts:55` |
| [`PiContextReport`](#interface-PiContextReport) | type | ×1 | ×2 | What Pi's context-usage widget reports for the contract's parts; `null`: the category is not in the widget. | `packages/harness-bridge/src/contextBreakdown.ts:69-83` |
| [`SizedDefinition`](#interface-SizedDefinition) | type | ×1 | ×2 | A definition as the breakdown sizes it: each context file as the block the agent gets. | `packages/harness-bridge/src/contextBreakdown.ts:58-60` |
| [`breakdownOf`](#interface-breakdownOf) | function | ×1 | ×2 | The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them. | `packages/harness-bridge/src/contextBreakdown.ts:94-99` |
| [`readPiContextUsage`](#interface-readPiContextUsage) | function | ×1 | ×1 | The report in a `context_usage` widget's `{ lines }`; `null` for anything not shaped as the extension writes it. | `packages/harness-bridge/src/contextBreakdown.ts:129-154` |
| [`withoutConversation`](#interface-withoutConversation) | function | ×1 | ×1 | `report` for a later turn than its own: its conversation numbers are out of date, the prompt's still hold. | `packages/harness-bridge/src/contextBreakdown.ts:157-159` |

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `packages/harness-bridge/src/contextBreakdown.ts:42` · constant · ×1 files · ×1 uses

```ts
export const CHARACTERS_PER_TOKEN
```

Rule of thumb converting characters to estimated tokens.

<a id="interface-CONTEXT_USAGE_WIDGET_KEY"></a>

**`CONTEXT_USAGE_WIDGET_KEY`** · `packages/harness-bridge/src/contextBreakdown.ts:55` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_USAGE_WIDGET_KEY
```

The widget key of Pi's context-usage extension.

<a id="interface-PiContextReport"></a>

**`PiContextReport`** · `packages/harness-bridge/src/contextBreakdown.ts:69-83` · type · ×1 files · ×2 uses

```ts
export type PiContextReport
```

What Pi's context-usage widget reports for the contract's parts; `null`: the category is not in the widget.

<a id="interface-SizedDefinition"></a>

**`SizedDefinition`** · `packages/harness-bridge/src/contextBreakdown.ts:58-60` · type · ×1 files · ×2 uses

```ts
export type SizedDefinition
```

A definition as the breakdown sizes it: each context file as the block the agent gets.

<a id="interface-breakdownOf"></a>

**`breakdownOf`** · `packages/harness-bridge/src/contextBreakdown.ts:94-99` · function · ×1 files · ×2 uses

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

**`readPiContextUsage`** · `packages/harness-bridge/src/contextBreakdown.ts:129-154` · function · ×1 files · ×1 uses

```ts
export function readPiContextUsage(widgetOutput: Json | undefined): PiContextReport | null
```

The report in a `context_usage` widget's `{ lines }`; `null` for anything not shaped as the extension writes it.

<a id="interface-withoutConversation"></a>

**`withoutConversation`** · `packages/harness-bridge/src/contextBreakdown.ts:157-159` · function · ×1 files · ×1 uses

```ts
export function withoutConversation(report: PiContextReport): PiContextReport
```

`report` for a later turn than its own: its conversation numbers are out of date, the prompt's still hold.
