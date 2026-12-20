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
| [`UnprovenCapabilitiesByHarness`](#interface-UnprovenCapabilitiesByHarness) | type | ×9 | ×9 | Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare. | `src/t3/turnControl.ts:49` |
| [`HarnessCapabilities`](#interface-HarnessCapabilities) | type | ×7 | ×11 | The capabilities a session of `harness` supports. | `src/t3/turnControl.ts:57` |
| [`requireSessionCapability`](#interface-requireSessionCapability) | function | ×4 | ×5 | Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`. | `src/t3/turnControl.ts:182-191` |
| [`interrupt`](#interface-interrupt) | function | ×1 | ×1 |  | `src/t3/turnControl.ts:108-123` |
| [`projectionOf`](#interface-projectionOf) | function | ×1 | ×1 |  | `src/t3/turnControl.ts:197-201` |
| [`send`](#interface-send) | function | ×1 | ×1 |  | `src/t3/turnControl.ts:68-106` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:41-46` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:51-54` |
| [`titleSeedOf`](#interface-titleSeedOf) | function | ×0 | ×0 | The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`. | `src/t3/turnControl.ts:176-179` |

<a id="interface-UnprovenCapabilitiesByHarness"></a>

**`UnprovenCapabilitiesByHarness`** · `src/t3/turnControl.ts:49` · type · ×9 files · ×9 uses

```ts
export type UnprovenCapabilitiesByHarness
```

Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare.

<a id="interface-HarnessCapabilities"></a>

**`HarnessCapabilities`** · `src/t3/turnControl.ts:57` · type · ×7 files · ×11 uses

```ts
export type HarnessCapabilities
```

The capabilities a session of `harness` supports.

<a id="interface-requireSessionCapability"></a>

**`requireSessionCapability`** · `src/t3/turnControl.ts:182-191` · function · ×4 files · ×5 uses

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

**`interrupt`** · `src/t3/turnControl.ts:108-123` · function · ×1 files · ×1 uses

```ts
export async function interrupt(wire: Wire, id: SessionId): Promise<void>
```

<a id="interface-projectionOf"></a>

**`projectionOf`** · `src/t3/turnControl.ts:197-201` · function · ×1 files · ×1 uses

```ts
export function projectionOf(wire: Wire, threadId: SessionId): Promise<T3ThreadProjection>
```

<a id="interface-send"></a>

**`send`** · `src/t3/turnControl.ts:68-106` · function · ×1 files · ×1 uses

```ts
export async function send(
  wire: Wire,
  id: SessionId,
  input: SendInput,
  capabilitiesOf: HarnessCapabilities,
): Promise<TurnId>
```

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/turnControl.ts:41-46` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/turnControl.ts:51-54` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-titleSeedOf"></a>

**`titleSeedOf`** · `src/t3/turnControl.ts:176-179` · function · ×0 files · ×0 uses

```ts
export function titleSeedOf(text: string): string
```

The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`.
