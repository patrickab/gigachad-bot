# `src/t3/engine.ts`

The `Engine` on the t3 fork: each operation as calls on one wire connection, failures as `EngineError`.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3Engine`](#interface-T3Engine) | class | ×1 | ×1 |  | `src/t3/engine.ts:66-241` |

<a id="interface-T3Engine"></a>

**`T3Engine`** · `src/t3/engine.ts:66-241` · class · ×1 files · ×1 uses

```ts
export class T3Engine implements Engine
```
