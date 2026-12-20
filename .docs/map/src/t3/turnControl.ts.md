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
- [`src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/removeTurn.ts`](removeTurn.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/t3/statusItems.ts`](statusItems.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnprovenCapabilitiesByHarness`](#interface-UnprovenCapabilitiesByHarness) | type | ×12 | ×12 | Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare. | `src/t3/turnControl.ts:50` |
| [`HarnessCapabilities`](#interface-HarnessCapabilities) | type | ×11 | ×16 | The capabilities a session of `harness` supports. | `src/t3/turnControl.ts:58` |
| [`requireSessionCapability`](#interface-requireSessionCapability) | function | ×6 | ×7 | Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`. | `src/t3/turnControl.ts:186-195` |
| [`interrupt`](#interface-interrupt) | function | ×2 | ×3 |  | `src/t3/turnControl.ts:111-126` |
| [`projectionOf`](#interface-projectionOf) | function | ×2 | ×3 |  | `src/t3/turnControl.ts:201-205` |
| [`send`](#interface-send) | function | ×2 | ×3 |  | `src/t3/turnControl.ts:69-109` |
| [`cancelRuns`](#interface-cancelRuns) | function | ×1 | ×1 | Drops each of `queuedRuns` from the fork's queue: they end `cancelled`. | `src/t3/turnControl.ts:129-134` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:41-47` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/turnControl.ts:52-55` |
| [`titleSeedOf`](#interface-titleSeedOf) | function | ×0 | ×0 | The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`. | `src/t3/turnControl.ts:180-183` |

<a id="interface-UnprovenCapabilitiesByHarness"></a>

**`UnprovenCapabilitiesByHarness`** · `src/t3/turnControl.ts:50` · type · ×12 files · ×12 uses

```ts
export type UnprovenCapabilitiesByHarness
```

Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare.

<a id="interface-HarnessCapabilities"></a>

**`HarnessCapabilities`** · `src/t3/turnControl.ts:58` · type · ×11 files · ×16 uses

```ts
export type HarnessCapabilities
```

The capabilities a session of `harness` supports.

<a id="interface-requireSessionCapability"></a>

**`requireSessionCapability`** · `src/t3/turnControl.ts:186-195` · function · ×6 files · ×7 uses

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

**`interrupt`** · `src/t3/turnControl.ts:111-126` · function · ×2 files · ×3 uses

```ts
export async function interrupt(wire: Wire, id: SessionId): Promise<void>
```

<a id="interface-projectionOf"></a>

**`projectionOf`** · `src/t3/turnControl.ts:201-205` · function · ×2 files · ×3 uses

```ts
export function projectionOf(wire: Wire, threadId: SessionId): Promise<T3ThreadProjection>
```

<a id="interface-send"></a>

**`send`** · `src/t3/turnControl.ts:69-109` · function · ×2 files · ×3 uses

```ts
export async function send(
  wire: Wire,
  id: SessionId,
  input: SendInput,
  capabilitiesOf: HarnessCapabilities,
): Promise<TurnId>
```

<a id="interface-cancelRuns"></a>

**`cancelRuns`** · `src/t3/turnControl.ts:129-134` · function · ×1 files · ×1 uses

```ts
export async function cancelRuns(wire: Wire, threadId: SessionId, queuedRuns: T3Run[]): Promise<void>
```

Drops each of `queuedRuns` from the fork's queue: they end `cancelled`.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/turnControl.ts:41-47` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/turnControl.ts:52-55` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-titleSeedOf"></a>

**`titleSeedOf`** · `src/t3/turnControl.ts:180-183` · function · ×0 files · ×0 uses

```ts
export function titleSeedOf(text: string): string
```

The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`.
