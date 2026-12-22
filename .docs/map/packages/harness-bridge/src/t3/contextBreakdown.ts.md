# `packages/harness-bridge/src/t3/contextBreakdown.ts`

A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): finds what the breakdown…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/contextBreakdown.ts`](../contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`packages/harness-bridge/src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)
- [`packages/harness-bridge/src/tools/listTools.ts`](../tools/listTools.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/contextBreakdown.ts:33` |
| [`contextBreakdown`](#interface-contextBreakdown) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/contextBreakdown.ts:58-82` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/contextBreakdown.ts:33` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-contextBreakdown"></a>

**`contextBreakdown`** · `packages/harness-bridge/src/t3/contextBreakdown.ts:58-82` · function · ×0 files · ×0 uses

```ts
export async function contextBreakdown(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  definitions: ThreadDefinitions,
  id: SessionId,
): Promise<ContextBreakdown>
```
