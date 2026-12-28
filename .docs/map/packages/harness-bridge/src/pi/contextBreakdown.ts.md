# `packages/harness-bridge/src/pi/contextBreakdown.ts`

Splits a session's used context tokens into parts, estimated or as Pi's context-usage extension reports them.

Consumes:
- The `context_usage` widget of Pi's context-usage extension, one line of JSON
- The `preamble` item of the report's `system` category, which holds a definition's system prompt with its context files' blocks
- The session's agent definition, each context file as the block the agent gets, and its transcript items

Provides:
- The breakdown of a usage into system prompt, context files, tools, MCP servers, skills and conversation parts

Invariants:
- Pure: no wire, process or file

Facts:
- A session with a definition gets its context files' tokens as their blocks' share, by characters, of the reported preamble, split over the files by block length and taken off the system prompt
- Without a `preamble` item or without context files nothing is split off: the context files keep their estimates and the system prompt is not reduced
- A session without a definition, started in a terminal, names context files by path from the report's `contextFiles`, where the context-usage extension lists what Pi loaded itself
- Each reported part replaces the estimate; a malformed widget reads as no report
- A tool `mcp__<server>__<tool>` belongs to the longest matching server name, every other tool to the built-ins
- `conversation` is the used tokens minus the definition parts, floored at 0

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×1 | ×1 | A rule of thumb, for estimates only. | `packages/harness-bridge/src/pi/contextBreakdown.ts:16` |
| [`CONTEXT_USAGE_WIDGET_KEY`](#interface-CONTEXT_USAGE_WIDGET_KEY) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/contextBreakdown.ts:26` |
| [`PiContextReport`](#interface-PiContextReport) | type | ×1 | ×2 | The tokens Pi's context-usage extension reports for the contract's parts; `null` where it reports none. | `packages/harness-bridge/src/pi/contextBreakdown.ts:41-54` |
| [`SizedDefinition`](#interface-SizedDefinition) | type | ×1 | ×1 | A definition as the breakdown sizes it: each context file as the block the agent gets. | `packages/harness-bridge/src/pi/contextBreakdown.ts:29-31` |
| [`breakdownOf`](#interface-breakdownOf) | function | ×1 | ×1 | The breakdown of `usage`. Without a `definition` its parts are those `report` names; with neither, all is conversation. | `packages/harness-bridge/src/pi/contextBreakdown.ts:63-81` |
| [`readPiContextUsage`](#interface-readPiContextUsage) | function | ×1 | ×1 | The report in the lines of the extension's widget; `null` for anything not shaped as the extension writes it. | `packages/harness-bridge/src/pi/contextBreakdown.ts:84-108` |
| [`withoutConversation`](#interface-withoutConversation) | function | ×1 | ×1 | `report` for a later turn than its own: its conversation numbers are out of date, the prompt's still hold. | `packages/harness-bridge/src/pi/contextBreakdown.ts:111-113` |

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:16` · constant · ×1 files · ×1 uses

```ts
export const CHARACTERS_PER_TOKEN
```

A rule of thumb, for estimates only.

<a id="interface-CONTEXT_USAGE_WIDGET_KEY"></a>

**`CONTEXT_USAGE_WIDGET_KEY`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:26` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_USAGE_WIDGET_KEY
```

<a id="interface-PiContextReport"></a>

**`PiContextReport`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:41-54` · type · ×1 files · ×2 uses

```ts
export type PiContextReport
```

The tokens Pi's context-usage extension reports for the contract's parts; `null` where it reports none.

<a id="interface-SizedDefinition"></a>

**`SizedDefinition`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:29-31` · type · ×1 files · ×1 uses

```ts
export type SizedDefinition
```

A definition as the breakdown sizes it: each context file as the block the agent gets.

<a id="interface-breakdownOf"></a>

**`breakdownOf`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:63-81` · function · ×1 files · ×1 uses

```ts
export function breakdownOf(
  usage: ContextUsage,
  definition: SizedDefinition | undefined,
  report: PiContextReport | null,
  transcriptItems: readonly TranscriptItem[],
): ContextBreakdown
```

The breakdown of `usage`. Without a `definition` its parts are those `report` names; with neither, all is conversation.

<a id="interface-readPiContextUsage"></a>

**`readPiContextUsage`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:84-108` · function · ×1 files · ×1 uses

```ts
export function readPiContextUsage(widgetLines: unknown): PiContextReport | null
```

The report in the lines of the extension's widget; `null` for anything not shaped as the extension writes it.

<a id="interface-withoutConversation"></a>

**`withoutConversation`** · `packages/harness-bridge/src/pi/contextBreakdown.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function withoutConversation(report: PiContextReport): PiContextReport
```

`report` for a later turn than its own: its conversation numbers are out of date, the prompt's still hold.
