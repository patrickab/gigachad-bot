# `packages/harness-bridge/src/t3/removeTurn.ts`

Removing a turn on the t3 fork (`removeTurn`, capability `checkpoints`): a rollback to the checkpoint before it.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/removeTurn.ts:20` |
| [`removeTurn`](#interface-removeTurn) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/removeTurn.ts:25-45` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/removeTurn.ts:20` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-removeTurn"></a>

**`removeTurn`** · `packages/harness-bridge/src/t3/removeTurn.ts:25-45` · function · ×0 files · ×0 uses

```ts
export async function removeTurn(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  turn: TurnId,
  { dryRun = false, restoreFiles = true }: { dryRun?: boolean; restoreFiles?: boolean } = {},
): Promise<TurnId[]>
```
