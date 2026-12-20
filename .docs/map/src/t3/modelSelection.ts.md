# `src/t3/modelSelection.ts`

Changing a t3 session's model and thinking level (`setModel`, capability `modelSwitch`) on the fork's…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/modelSelection.ts:30` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/modelSelection.ts:31` |
| [`setModel`](#interface-setModel) | function | ×0 | ×0 |  | `src/t3/modelSelection.ts:38-62` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/modelSelection.ts:30` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/modelSelection.ts:31` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-setModel"></a>

**`setModel`** · `src/t3/modelSelection.ts:38-62` · function · ×0 files · ×0 uses

```ts
export async function setModel(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: ModelChange,
): Promise<SessionSummary>
```
