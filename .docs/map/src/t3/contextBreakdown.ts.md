# `src/t3/contextBreakdown.ts`

A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): the used tokens split…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)
- [`src/tools/listTools.ts`](../tools/listTools.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/contextBreakdown.ts:52` |
| [`KnownSizes`](#interface-KnownSizes) | type | ×0 | ×0 | Sizes the adapter knows beyond the definition's text: measured built-in tools and the MCP servers' listed tools. | `src/t3/contextBreakdown.ts:73-77` |
| [`PiContextReport`](#interface-PiContextReport) | type | ×0 | ×0 | What Pi's context-usage record reports for the contract's parts; `null`: the category is not in the record. | `src/t3/contextBreakdown.ts:98-112` |
| [`breakdownOf`](#interface-breakdownOf) | function | ×0 | ×0 | The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them. | `src/t3/contextBreakdown.ts:152-173` |
| [`contextBreakdown`](#interface-contextBreakdown) | function | ×0 | ×0 |  | `src/t3/contextBreakdown.ts:125-149` |
| [`readPiContextUsage`](#interface-readPiContextUsage) | function | ×0 | ×0 | The report in a `pi.widget/context_usage` record's output; `null` for anything not shaped as the extension writes it. | `src/t3/contextBreakdown.ts:176-201` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/contextBreakdown.ts:52` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-KnownSizes"></a>

**`KnownSizes`** · `src/t3/contextBreakdown.ts:73-77` · type · ×0 files · ×0 uses

```ts
export type KnownSizes
```

Sizes the adapter knows beyond the definition's text: measured built-in tools and the MCP servers' listed tools.

<a id="interface-PiContextReport"></a>

**`PiContextReport`** · `src/t3/contextBreakdown.ts:98-112` · type · ×0 files · ×0 uses

```ts
export type PiContextReport
```

What Pi's context-usage record reports for the contract's parts; `null`: the category is not in the record.

<a id="interface-breakdownOf"></a>

**`breakdownOf`** · `src/t3/contextBreakdown.ts:152-173` · function · ×0 files · ×0 uses

```ts
export function breakdownOf(
  usage: ContextUsage,
  definition: HeldDefinition | undefined,
  report: PiContextReport | null,
  transcriptItems: readonly TranscriptItem[],
  sizes: KnownSizes = {},
): ContextBreakdown | null
```

The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them.

<a id="interface-contextBreakdown"></a>

**`contextBreakdown`** · `src/t3/contextBreakdown.ts:125-149` · function · ×0 files · ×0 uses

```ts
export async function contextBreakdown(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  definitions: ThreadDefinitions,
  id: SessionId,
): Promise<ContextBreakdown>
```

<a id="interface-readPiContextUsage"></a>

**`readPiContextUsage`** · `src/t3/contextBreakdown.ts:176-201` · function · ×0 files · ×0 uses

```ts
export function readPiContextUsage(widgetOutput: Json | undefined): PiContextReport | null
```

The report in a `pi.widget/context_usage` record's output; `null` for anything not shaped as the extension writes it.
