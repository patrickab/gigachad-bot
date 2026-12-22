# `src/pi/service/modelSwitch.ts`

Changes a session's model and thinking level, through Pi when it runs, else by appending to the session file.

With a live Pi it sends `set_model`, then `set_thinking_level` for any passed level, since Pi's `set_model` may move the level itself (settings' per-model level, else `defaultThinkingLevel`, else the current one); the reported level is read back from the file Pi wrote. Without a process it appends `model_change` and `thinking_level_change` entries under the writer lock, and a model alone keeps the recorded level.

Consumes:
- Pi `set_model` {provider, modelId}, `set_thinking_level` {level}
- ModelList for validation
- session file entries parsed by sessionFile.ts

Provides:
- MODEL_SWITCH_METHODS.setModel (sessions.setModel)

Invariants:
- A model Pi does not offer or a level the target model does not list rejects invalid_input before anything changes
- A level passed to setModel holds afterwards: on the live path it is sent after `set_model`; Pi records it only when it changes
- The model_change entry is written every time; the file path writes a thinking_level_change only when the level differs from the current one
- The file path never writes the clamped thinking level Pi's live path would record for a model lacking the current level

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/models.ts`](models.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/sessionFile.ts`](../sessionFile.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MODEL_SWITCH_METHODS`](#interface-MODEL_SWITCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. | `src/pi/service/modelSwitch.ts:28-30` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/modelSwitch.ts:61` |

<a id="interface-MODEL_SWITCH_METHODS"></a>

**`MODEL_SWITCH_METHODS`** · `src/pi/service/modelSwitch.ts:28-30` · constant · ×1 files · ×1 uses

```ts
export const MODEL_SWITCH_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/modelSwitch.ts:61` · unknown · ×1 files · ×1 uses
