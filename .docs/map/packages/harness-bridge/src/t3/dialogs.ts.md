# `packages/harness-bridge/src/t3/dialogs.ts`

Extension dialogs of a t3 session (`pendingDialogs`, `answerDialog`, capability `dialogs`) and the one mapping of the…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isOpenDialogItem`](#interface-isOpenDialogItem) | function | ×2 | ×3 | Whether a fork turn item shows a runtime request that still waits for its answer. | `packages/harness-bridge/src/t3/dialogs.ts:131-134` |
| [`respondToRuntimeRequest`](#interface-respondToRuntimeRequest) | function | ×2 | ×2 | Answers the fork's runtime request `forkRequestId` of thread `threadId`. | `packages/harness-bridge/src/t3/dialogs.ts:114-122` |
| [`ForkResponse`](#interface-ForkResponse) | type | ×1 | ×1 |  | `packages/harness-bridge/src/t3/dialogs.ts:76-79` |
| [`T3DialogItem`](#interface-T3DialogItem) | type | ×1 | ×1 | The turn item that shows a runtime request. | `packages/harness-bridge/src/t3/dialogs.ts:68-72` |
| [`T3RuntimeRequest`](#interface-T3RuntimeRequest) | type | ×1 | ×4 | One record of the projection's `runtimeRequests`, as far as this adapter reads it. | `packages/harness-bridge/src/t3/dialogs.ts:52-57` |
| [`dialogOutcomeOf`](#interface-dialogOutcomeOf) | function | ×1 | ×1 | How an ended runtime request ended; `undefined` while it is pending. | `packages/harness-bridge/src/t3/dialogs.ts:137-141` |
| [`encodeDialogRequestId`](#interface-encodeDialogRequestId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/t3/dialogs.ts:143-145` |
| [`isDialogHarness`](#interface-isDialogHarness) | function | ×1 | ×2 | Whether the session events of a thread on `harness` carry dialog events. | `packages/harness-bridge/src/t3/dialogs.ts:125-128` |
| [`toDialogRequest`](#interface-toDialogRequest) | function | ×1 | ×1 |  | `packages/harness-bridge/src/t3/dialogs.ts:147-168` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/dialogs.ts:40` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/dialogs.ts:41-44` |
| [`answerDialog`](#interface-answerDialog) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/dialogs.ts:97-111` |
| [`pendingDialogs`](#interface-pendingDialogs) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/dialogs.ts:81-95` |

<a id="interface-isOpenDialogItem"></a>

**`isOpenDialogItem`** · `packages/harness-bridge/src/t3/dialogs.ts:131-134` · function · ×2 files · ×3 uses

```ts
export function isOpenDialogItem(item: T3TurnItem): item is T3DialogItem
```

Whether a fork turn item shows a runtime request that still waits for its answer.

<a id="interface-respondToRuntimeRequest"></a>

**`respondToRuntimeRequest`** · `packages/harness-bridge/src/t3/dialogs.ts:114-122` · function · ×2 files · ×2 uses

```ts
export async function respondToRuntimeRequest(
  wire: Wire,
  threadId: string,
  forkRequestId: string,
  response: ForkResponse,
): Promise<void>
```

Answers the fork's runtime request `forkRequestId` of thread `threadId`.

<a id="interface-ForkResponse"></a>

**`ForkResponse`** · `packages/harness-bridge/src/t3/dialogs.ts:76-79` · type · ×1 files · ×1 uses

```ts
export type ForkResponse
```

<a id="interface-T3DialogItem"></a>

**`T3DialogItem`** · `packages/harness-bridge/src/t3/dialogs.ts:68-72` · type · ×1 files · ×1 uses

```ts
export type T3DialogItem
```

The turn item that shows a runtime request.

<a id="interface-T3RuntimeRequest"></a>

**`T3RuntimeRequest`** · `packages/harness-bridge/src/t3/dialogs.ts:52-57` · type · ×1 files · ×4 uses

```ts
export type T3RuntimeRequest
```

One record of the projection's `runtimeRequests`, as far as this adapter reads it.

<a id="interface-dialogOutcomeOf"></a>

**`dialogOutcomeOf`** · `packages/harness-bridge/src/t3/dialogs.ts:137-141` · function · ×1 files · ×1 uses

```ts
export function dialogOutcomeOf(request: T3RuntimeRequest): DialogOutcome | undefined
```

How an ended runtime request ended; `undefined` while it is pending.

<a id="interface-encodeDialogRequestId"></a>

**`encodeDialogRequestId`** · `packages/harness-bridge/src/t3/dialogs.ts:143-145` · function · ×1 files · ×1 uses

```ts
export function encodeDialogRequestId(threadId: string, forkRequestId: string): string
```

<a id="interface-isDialogHarness"></a>

**`isDialogHarness`** · `packages/harness-bridge/src/t3/dialogs.ts:125-128` · function · ×1 files · ×2 uses

```ts
export function isDialogHarness(harness: HarnessId): boolean
```

Whether the session events of a thread on `harness` carry dialog events.

<a id="interface-toDialogRequest"></a>

**`toDialogRequest`** · `packages/harness-bridge/src/t3/dialogs.ts:147-168` · function · ×1 files · ×1 uses

```ts
export function toDialogRequest(item: T3DialogItem): DialogRequest
```

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/dialogs.ts:40` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/dialogs.ts:41-44` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-answerDialog"></a>

**`answerDialog`** · `packages/harness-bridge/src/t3/dialogs.ts:97-111` · function · ×0 files · ×0 uses

```ts
export async function answerDialog(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  requestId: string,
  answer: DialogAnswer,
): Promise<void>
```

<a id="interface-pendingDialogs"></a>

**`pendingDialogs`** · `packages/harness-bridge/src/t3/dialogs.ts:81-95` · function · ×0 files · ×0 uses

```ts
export async function pendingDialogs(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<DialogRequest[]>
```
