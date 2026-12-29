# `packages/harness-bridge/src/pi/service/modelSwitch.ts`

Changes a session's model and thinking level, also while a turn runs.

Consumes:
- Pi's list of available models with their thinking levels
- The shared way of making a recorded change (`recordedChange.ts`), which decides between the running Pi process and the session file and takes the writer lock

Provides:
- The change recorded the way Pi records it, and the session's new summary, announced

Invariants:
- The input is checked before anything changes: the model must be offered and the level must exist for the target model
- A passed thinking level is set after the model, because switching the model can move the level

Facts:
- A model alone behaves differently by case: a running Pi applies its configured level for that model, without a process the recorded level stays
- Without a process a model is recorded every time, a level only when it differs from the current one

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/modelSwitch.ts:29` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:29` · unknown · ×1 files · ×1 uses
