# `src/t3/contextBreakdown.ts`

A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): finds what the breakdown…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/contextBreakdown.ts`](../contextBreakdown.ts.md)
- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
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
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/contextBreakdown.ts:33` |
| [`contextBreakdown`](#interface-contextBreakdown) | function | ×0 | ×0 |  | `src/t3/contextBreakdown.ts:58-82` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/contextBreakdown.ts:33` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-contextBreakdown"></a>

**`contextBreakdown`** · `src/t3/contextBreakdown.ts:58-82` · function · ×0 files · ×0 uses

```ts
export async function contextBreakdown(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  definitions: ThreadDefinitions,
  id: SessionId,
): Promise<ContextBreakdown>
```
