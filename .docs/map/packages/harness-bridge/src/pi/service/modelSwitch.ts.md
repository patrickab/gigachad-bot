# `packages/harness-bridge/src/pi/service/modelSwitch.ts`

Changes a session's model and thinking level, also while a turn runs.

Consumes:
- Pi's list of available models with their thinking levels
- The session's running Pi process when there is one, else the session file

Provides:
- The change recorded the way Pi records it, and the session's new summary, announced

Invariants:
- Everything is checked before anything changes: the model must be offered and the level must exist for the target model
- With a running Pi process the change goes through it, since that process is the file's writer; the file is written directly only without one
- A passed thinking level is set after the model, because switching the model can move the level

Facts:
- No Pi process of the session is started for a switch: the next one reads the change from the file
- A model alone behaves differently by case: a running Pi applies its configured level for that model, without a process the recorded level stays
- A switch through a running Pi takes no writer lock, so the check for a Pi outside the service does not apply to it
- The entries appended directly hang on the file's last entry

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MODEL_SWITCH_METHODS`](#interface-MODEL_SWITCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. | `packages/harness-bridge/src/pi/service/modelSwitch.ts:27-29` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/modelSwitch.ts:60` |

<a id="interface-MODEL_SWITCH_METHODS"></a>

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:27-29` · constant · ×1 files · ×1 uses

```ts
export const MODEL_SWITCH_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:60` · unknown · ×1 files · ×1 uses
