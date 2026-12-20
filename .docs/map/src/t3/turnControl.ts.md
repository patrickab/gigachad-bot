# `src/t3/turnControl.ts`

Turn control on the t3 fork: starting a turn with its delivery (`send`, `steer`, `queue`) and `interrupt`.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/browser.ts`](browser.ts.md)
- [`src/t3/commands.ts`](commands.ts.md)
- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnprovenCapabilitiesByHarness`](#interface-UnprovenCapabilitiesByHarness) | type | ×9 | ×9 | Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare. | `src/t3/turnControl.ts:47` |
| [`HarnessCapabilities`](#interface-HarnessCapabilities) | type | ×7 | ×11 | The capabilities a session of `harness` supports. | `src/t3/turnControl.ts:55` |
| [`requireSessionCapability`](#interface-requireSessionCapability) | function | ×4 | ×5 | Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`. | `src/t3/turnControl.ts:168-177` |
| [`interrupt`](#interface-interrupt) | function | ×1 | ×1 |  | `src/t3/turnControl.ts:106-121` |
| [`projectionOf`](#interface-projectionOf) | function | ×1 | ×1 |  | `src/t3/turnControl.ts:183-187` |
| [`send`](#interface-send) | function | ×1 | ×1 |  | `src/t3/turnControl.ts:66-104` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:39-44` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:49-52` |

<a id="interface-UnprovenCapabilitiesByHarness"></a>

**`UnprovenCapabilitiesByHarness`** · `src/t3/turnControl.ts:47` · type · ×9 files · ×9 uses

```ts
export type UnprovenCapabilitiesByHarness
```

Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare.

<a id="interface-HarnessCapabilities"></a>

**`HarnessCapabilities`** · `src/t3/turnControl.ts:55` · type · ×7 files · ×11 uses

```ts
export type HarnessCapabilities
```

The capabilities a session of `harness` supports.

<a id="interface-requireSessionCapability"></a>

**`requireSessionCapability`** · `src/t3/turnControl.ts:168-177` · function · ×4 files · ×5 uses

```ts
export async function requireSessionCapability(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  capability: Capability,
): Promise<T3Thread>
```

Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`.

<a id="interface-interrupt"></a>

**`interrupt`** · `src/t3/turnControl.ts:106-121` · function · ×1 files · ×1 uses

```ts
export async function interrupt(wire: Wire, id: SessionId): Promise<void>
```

<a id="interface-projectionOf"></a>

**`projectionOf`** · `src/t3/turnControl.ts:183-187` · function · ×1 files · ×1 uses

```ts
export function projectionOf(wire: Wire, threadId: SessionId): Promise<T3ThreadProjection>
```

<a id="interface-send"></a>

**`send`** · `src/t3/turnControl.ts:66-104` · function · ×1 files · ×1 uses

```ts
export async function send(
  wire: Wire,
  id: SessionId,
  input: SendInput,
  capabilitiesOf: HarnessCapabilities,
): Promise<TurnId>
```

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/turnControl.ts:39-44` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/turnControl.ts:49-52` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```
