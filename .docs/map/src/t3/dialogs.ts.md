# `src/t3/dialogs.ts`

Extension dialogs of a t3 session (`pendingDialogs`, `answerDialog`, capability `dialogs`) and the one mapping of the…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3RuntimeRequest`](#interface-T3RuntimeRequest) | type | ×1 | ×3 | One record of the projection's `runtimeRequests`, as far as this adapter reads it. | `src/t3/dialogs.ts:49-54` |
| [`dialogOutcomeOf`](#interface-dialogOutcomeOf) | function | ×1 | ×1 | How an ended runtime request ended; `undefined` while it is pending. | `src/t3/dialogs.ts:122-126` |
| [`encodeDialogRequestId`](#interface-encodeDialogRequestId) | function | ×1 | ×1 |  | `src/t3/dialogs.ts:128-130` |
| [`isDialogHarness`](#interface-isDialogHarness) | function | ×1 | ×2 | Whether the session events of a thread on `harness` carry dialog events. | `src/t3/dialogs.ts:110-113` |
| [`isOpenDialogItem`](#interface-isOpenDialogItem) | function | ×1 | ×1 | Whether a fork turn item shows a runtime request that still waits for its answer. | `src/t3/dialogs.ts:116-119` |
| [`toDialogRequest`](#interface-toDialogRequest) | function | ×1 | ×1 |  | `src/t3/dialogs.ts:132-153` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/dialogs.ts:37` |
| [`T3DialogItem`](#interface-T3DialogItem) | type | ×0 | ×0 | The turn item that shows a runtime request. | `src/t3/dialogs.ts:65-69` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/dialogs.ts:38-41` |
| [`answerDialog`](#interface-answerDialog) | function | ×0 | ×0 |  | `src/t3/dialogs.ts:91-107` |
| [`pendingDialogs`](#interface-pendingDialogs) | function | ×0 | ×0 |  | `src/t3/dialogs.ts:75-89` |

<a id="interface-T3RuntimeRequest"></a>

**`T3RuntimeRequest`** · `src/t3/dialogs.ts:49-54` · type · ×1 files · ×3 uses

```ts
export type T3RuntimeRequest
```

One record of the projection's `runtimeRequests`, as far as this adapter reads it.

<a id="interface-dialogOutcomeOf"></a>

**`dialogOutcomeOf`** · `src/t3/dialogs.ts:122-126` · function · ×1 files · ×1 uses

```ts
export function dialogOutcomeOf(request: T3RuntimeRequest): DialogOutcome | undefined
```

How an ended runtime request ended; `undefined` while it is pending.

<a id="interface-encodeDialogRequestId"></a>

**`encodeDialogRequestId`** · `src/t3/dialogs.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function encodeDialogRequestId(threadId: string, forkRequestId: string): string
```

<a id="interface-isDialogHarness"></a>

**`isDialogHarness`** · `src/t3/dialogs.ts:110-113` · function · ×1 files · ×2 uses

```ts
export function isDialogHarness(harness: HarnessId): boolean
```

Whether the session events of a thread on `harness` carry dialog events.

<a id="interface-isOpenDialogItem"></a>

**`isOpenDialogItem`** · `src/t3/dialogs.ts:116-119` · function · ×1 files · ×1 uses

```ts
export function isOpenDialogItem(item: T3TurnItem): item is T3DialogItem
```

Whether a fork turn item shows a runtime request that still waits for its answer.

<a id="interface-toDialogRequest"></a>

**`toDialogRequest`** · `src/t3/dialogs.ts:132-153` · function · ×1 files · ×1 uses

```ts
export function toDialogRequest(item: T3DialogItem): DialogRequest
```

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/dialogs.ts:37` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-T3DialogItem"></a>

**`T3DialogItem`** · `src/t3/dialogs.ts:65-69` · type · ×0 files · ×0 uses

```ts
export type T3DialogItem
```

The turn item that shows a runtime request.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/dialogs.ts:38-41` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-answerDialog"></a>

**`answerDialog`** · `src/t3/dialogs.ts:91-107` · function · ×0 files · ×0 uses

```ts
export async function answerDialog(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  requestId: string,
  answer: DialogAnswer,
): Promise<void>
```

<a id="interface-pendingDialogs"></a>

**`pendingDialogs`** · `src/t3/dialogs.ts:75-89` · function · ×0 files · ×0 uses

```ts
export async function pendingDialogs(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<DialogRequest[]>
```
