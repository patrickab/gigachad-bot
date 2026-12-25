# `packages/harness-bridge/src/pi/service/stepHooks.ts`

Operation group of `RunHooks.afterStep` (capability `stepHooks`): which sessions have the hook, and the steps their Pi…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/longPoll.ts`](longPoll.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`STEP_HOOK_METHODS`](#interface-STEP_HOOK_METHODS) | constant | ×2 | ×4 | The service methods `runHooks.ts` calls for `afterStep`. | `packages/harness-bridge/src/pi/service/stepHooks.ts:35-40` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:76` |
| [`writeStepHook`](#interface-writeStepHook) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:82-84` |
| [`DecideStepInput`](#interface-DecideStepInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:49` |
| [`IsHookedInput`](#interface-IsHookedInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:42` |
| [`NextStep`](#interface-NextStep) | type | ×0 | ×0 | A step waiting for its decision; `null` when none came within the long poll. | `packages/harness-bridge/src/pi/service/stepHooks.ts:47` |
| [`NextStepInput`](#interface-NextStepInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:44` |
| [`STEP_CLIENT_GRACE_MS`](#interface-STEP_CLIENT_GRACE_MS) | constant | ×0 | ×0 | How long a step waits for a client with the hook: outlasts a client's reconnect and restart. | `packages/harness-bridge/src/pi/service/stepHooks.ts:52` |

<a id="interface-STEP_HOOK_METHODS"></a>

**`STEP_HOOK_METHODS`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:35-40` · constant · ×2 files · ×4 uses

```ts
export const STEP_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `afterStep`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:76` · unknown · ×1 files · ×1 uses

<a id="interface-writeStepHook"></a>

**`writeStepHook`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:82-84` · function · ×1 files · ×1 uses

```ts
export async function writeStepHook(stateDir: string, id: SessionId): Promise<void>
```

<a id="interface-DecideStepInput"></a>

**`DecideStepInput`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:49` · type · ×0 files · ×0 uses

```ts
export type DecideStepInput
```

<a id="interface-IsHookedInput"></a>

**`IsHookedInput`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:42` · type · ×0 files · ×0 uses

```ts
export type IsHookedInput
```

<a id="interface-NextStep"></a>

**`NextStep`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:47` · type · ×0 files · ×0 uses

```ts
export type NextStep
```

A step waiting for its decision; `null` when none came within the long poll.

<a id="interface-NextStepInput"></a>

**`NextStepInput`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:44` · type · ×0 files · ×0 uses

```ts
export type NextStepInput
```

<a id="interface-STEP_CLIENT_GRACE_MS"></a>

**`STEP_CLIENT_GRACE_MS`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:52` · constant · ×0 files · ×0 uses

```ts
export const STEP_CLIENT_GRACE_MS
```

How long a step waits for a client with the hook: outlasts a client's reconnect and restart.
