# `packages/harness-bridge/src/t3/modelSelection.ts`

Changing a t3 session's model and thinking level (`setModel`, capability `modelSwitch`) on the fork's…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/modelSelection.ts:30` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/modelSelection.ts:31` |
| [`listedModelOf`](#interface-listedModelOf) | function | ×0 | ×0 | The harness's model `model` as the fork lists it; rejects `invalid_input` when the harness does not list it. | `packages/harness-bridge/src/t3/modelSelection.ts:63-73` |
| [`setModel`](#interface-setModel) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/modelSelection.ts:35-60` |
| [`thinkingOptionsFor`](#interface-thinkingOptionsFor) | function | ×0 | ×0 | The selection options that run `model` at `thinking`, under the model's own reasoning option id. The option ids differ… | `packages/harness-bridge/src/t3/modelSelection.ts:79-89` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/modelSelection.ts:30` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/modelSelection.ts:31` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-listedModelOf"></a>

**`listedModelOf`** · `packages/harness-bridge/src/t3/modelSelection.ts:63-73` · function · ×0 files · ×0 uses

```ts
export async function listedModelOf(
  wire: Wire,
  harness: HarnessId,
  model: ModelId,
): Promise<{ wireModel: T3ProviderModel }>
```

The harness's model `model` as the fork lists it; rejects `invalid_input` when the harness does not list it.

<a id="interface-setModel"></a>

**`setModel`** · `packages/harness-bridge/src/t3/modelSelection.ts:35-60` · function · ×0 files · ×0 uses

```ts
export async function setModel(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: ModelChange,
): Promise<SessionSummary>
```

<a id="interface-thinkingOptionsFor"></a>

**`thinkingOptionsFor`** · `packages/harness-bridge/src/t3/modelSelection.ts:79-89` · function · ×0 files · ×0 uses

```ts
export function thinkingOptionsFor(
  model: T3ProviderModel,
  thinking: ThinkingLevel | null,
): { id: string; value: string }[]
```

The selection options that run `model` at `thinking`, under the model's own reasoning option id. The option ids
differ per agent, so any reasoning option of the previous model is dropped first.
