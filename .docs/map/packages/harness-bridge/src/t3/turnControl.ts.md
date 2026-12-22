# `packages/harness-bridge/src/t3/turnControl.ts`

Turn control on the t3 fork: starting a turn with its delivery (`send`, `steer`, `queue`) and `interrupt`.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/browser.ts`](browser.ts.md)
- [`packages/harness-bridge/src/t3/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`packages/harness-bridge/src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/removeTurn.ts`](removeTurn.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/t3/sessionSetup.ts`](sessionSetup.ts.md)
- [`packages/harness-bridge/src/t3/statusItems.ts`](statusItems.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessCapabilities`](#interface-HarnessCapabilities) | type | ×12 | ×18 | The capabilities a session of `harness` supports. | `packages/harness-bridge/src/t3/turnControl.ts:61` |
| [`UnprovenCapabilitiesByHarness`](#interface-UnprovenCapabilitiesByHarness) | type | ×12 | ×12 | Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare. | `packages/harness-bridge/src/t3/turnControl.ts:53` |
| [`requireSessionCapability`](#interface-requireSessionCapability) | function | ×6 | ×7 | Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`. | `packages/harness-bridge/src/t3/turnControl.ts:227-236` |
| [`projectionOf`](#interface-projectionOf) | function | ×4 | ×6 |  | `packages/harness-bridge/src/t3/turnControl.ts:242-246` |
| [`interrupt`](#interface-interrupt) | function | ×2 | ×3 |  | `packages/harness-bridge/src/t3/turnControl.ts:150-165` |
| [`send`](#interface-send) | function | ×2 | ×3 |  | `packages/harness-bridge/src/t3/turnControl.ts:75-111` |
| [`Dispatch`](#interface-Dispatch) | type | ×1 | ×1 | Dispatches one message with `dispatchMode` under `messageId`. | `packages/harness-bridge/src/t3/turnControl.ts:73` |
| [`cancelRuns`](#interface-cancelRuns) | function | ×1 | ×1 | Drops each of `queuedRuns` from the fork's queue: they end `cancelled`. | `packages/harness-bridge/src/t3/turnControl.ts:168-173` |
| [`dispatchMessage`](#interface-dispatchMessage) | function | ×1 | ×1 | Dispatches a message; without a non-empty `titleSeed` it never titles the thread. | `packages/harness-bridge/src/t3/turnControl.ts:190-214` |
| [`runInProgressOf`](#interface-runInProgressOf) | function | ×1 | ×1 | The run a steer joins; rejects `conflict` when the session has only queued runs. | `packages/harness-bridge/src/t3/turnControl.ts:125-131` |
| [`startIdleTurn`](#interface-startIdleTurn) | function | ×1 | ×1 | Starts a turn on a session without an active run, first cancelling its held runs. | `packages/harness-bridge/src/t3/turnControl.ts:114-122` |
| [`steerRun`](#interface-steerRun) | function | ×1 | ×1 | Steers a message into the run in progress `target`; `undefined` when the run ended before the steer reached it. | `packages/harness-bridge/src/t3/turnControl.ts:134-148` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/turnControl.ts:44-50` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/turnControl.ts:55-58` |
| [`titleSeedOf`](#interface-titleSeedOf) | function | ×0 | ×0 | The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`. | `packages/harness-bridge/src/t3/turnControl.ts:221-224` |

<a id="interface-HarnessCapabilities"></a>

**`HarnessCapabilities`** · `packages/harness-bridge/src/t3/turnControl.ts:61` · type · ×12 files · ×18 uses

```ts
export type HarnessCapabilities
```

The capabilities a session of `harness` supports.

<a id="interface-UnprovenCapabilitiesByHarness"></a>

**`UnprovenCapabilitiesByHarness`** · `packages/harness-bridge/src/t3/turnControl.ts:53` · type · ×12 files · ×12 uses

```ts
export type UnprovenCapabilitiesByHarness
```

Per bare harness id, capabilities of a group's `CAPABILITIES` that harness does not declare.

<a id="interface-requireSessionCapability"></a>

**`requireSessionCapability`** · `packages/harness-bridge/src/t3/turnControl.ts:227-236` · function · ×6 files · ×7 uses

```ts
export async function requireSessionCapability(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  capability: Capability,
): Promise<T3Thread>
```

Rejects `not_found` for an unknown session and `unsupported` when its harness does not declare `capability`.

<a id="interface-projectionOf"></a>

**`projectionOf`** · `packages/harness-bridge/src/t3/turnControl.ts:242-246` · function · ×4 files · ×6 uses

```ts
export function projectionOf(wire: Wire, threadId: SessionId): Promise<T3ThreadProjection>
```

<a id="interface-interrupt"></a>

**`interrupt`** · `packages/harness-bridge/src/t3/turnControl.ts:150-165` · function · ×2 files · ×3 uses

```ts
export async function interrupt(wire: Wire, id: SessionId): Promise<void>
```

<a id="interface-send"></a>

**`send`** · `packages/harness-bridge/src/t3/turnControl.ts:75-111` · function · ×2 files · ×3 uses

```ts
export async function send(
  wire: Wire,
  id: SessionId,
  input: SendInput,
  capabilitiesOf: HarnessCapabilities,
): Promise<TurnId>
```

<a id="interface-Dispatch"></a>

**`Dispatch`** · `packages/harness-bridge/src/t3/turnControl.ts:73` · type · ×1 files · ×1 uses

```ts
export type Dispatch
```

Dispatches one message with `dispatchMode` under `messageId`.

<a id="interface-cancelRuns"></a>

**`cancelRuns`** · `packages/harness-bridge/src/t3/turnControl.ts:168-173` · function · ×1 files · ×1 uses

```ts
export async function cancelRuns(wire: Wire, threadId: SessionId, queuedRuns: T3Run[]): Promise<void>
```

Drops each of `queuedRuns` from the fork's queue: they end `cancelled`.

<a id="interface-dispatchMessage"></a>

**`dispatchMessage`** · `packages/harness-bridge/src/t3/turnControl.ts:190-214` · function · ×1 files · ×1 uses

```ts
export function dispatchMessage(
  wire: Wire,
  { titleSeed, ...message }: {
    threadId: string;
    messageId: string;
    text: string;
    context?: T3MessageContext;
    attachments: readonly unknown[];
    dispatchMode: DispatchMode;
    titleSeed?: string;
  },
): Promise<unknown>
```

Dispatches a message; without a non-empty `titleSeed` it never titles the thread.

<a id="interface-runInProgressOf"></a>

**`runInProgressOf`** · `packages/harness-bridge/src/t3/turnControl.ts:125-131` · function · ×1 files · ×1 uses

```ts
export function runInProgressOf(id: SessionId, runs: T3Run[]): T3Run
```

The run a steer joins; rejects `conflict` when the session has only queued runs.

<a id="interface-startIdleTurn"></a>

**`startIdleTurn`** · `packages/harness-bridge/src/t3/turnControl.ts:114-122` · function · ×1 files · ×1 uses

```ts
export async function startIdleTurn(
  wire: Wire,
  id: SessionId,
  runs: T3Run[],
  dispatch: Dispatch,
): Promise<TurnId>
```

Starts a turn on a session without an active run, first cancelling its held runs.

<a id="interface-steerRun"></a>

**`steerRun`** · `packages/harness-bridge/src/t3/turnControl.ts:134-148` · function · ×1 files · ×1 uses

```ts
export async function steerRun(
  wire: Wire,
  id: SessionId,
  target: T3Run,
  dispatch: Dispatch,
  messageId: string = crypto.randomUUID(),
): Promise<TurnId | undefined>
```

Steers a message into the run in progress `target`; `undefined` when the run ended before the steer reached it.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/turnControl.ts:44-50` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/turnControl.ts:55-58` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-titleSeedOf"></a>

**`titleSeedOf`** · `packages/harness-bridge/src/t3/turnControl.ts:221-224` · function · ×0 files · ×0 uses

```ts
export function titleSeedOf(text: string): string
```

The message text as a provisional title: references as their labels, on one line, cut to `TITLE_SEED_CHARS`.
