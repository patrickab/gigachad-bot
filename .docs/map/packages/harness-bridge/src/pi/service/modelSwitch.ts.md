# `packages/harness-bridge/src/pi/service/modelSwitch.ts`

Changes a session's model and thinking level, also while a turn runs.

Consumes:
- Pi's list of available models with their thinking levels
- The session's running Pi process when there is one, else the session file
- The per-session writer lock, which refuses a session open in another Pi and records the service's own writes

Provides:
- The change recorded the way Pi records it, and the session's new summary, announced

Invariants:
- The input is checked before anything changes: the model must be offered and the level must exist for the target model
- With a running Pi process the change goes through it, since that process is the file's writer; the file is written directly only without one
- Outside a turn running in Pi the change holds the writer lock, and a Pi process that lacks entries of the file is restarted before it takes the change; otherwise the other writer's turns drop off the active branch
- A passed thinking level is set after the model, because switching the model can move the level

Facts:
- While a turn runs in Pi the change takes no lock: the turn holds it until its end, so waiting would delay the change past the turn
- A change that arrives while a turn is still on its way to Pi waits for that turn's end
- For a process started while waiting for the lock, the change calls liveSessionHoldingFile of the sessions, since writeThroughPi takes the lock itself and would deadlock
- Without a process none is started for a switch: the next one reads the change from the file
- A model alone behaves differently by case: a running Pi applies its configured level for that model, without a process the recorded level stays
- The entries appended directly hang on the file's last entry

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MODEL_SWITCH_METHODS`](#interface-MODEL_SWITCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. | `packages/harness-bridge/src/pi/service/modelSwitch.ts:22-24` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/modelSwitch.ts:46` |

<a id="interface-MODEL_SWITCH_METHODS"></a>

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:22-24` · constant · ×1 files · ×1 uses

```ts
export const MODEL_SWITCH_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:46` · unknown · ×1 files · ×1 uses
