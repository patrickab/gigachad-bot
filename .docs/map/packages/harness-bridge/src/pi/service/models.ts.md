# `packages/harness-bridge/src/pi/service/models.ts`

Knows which models Pi offers, with their context windows and thinking levels.

Consumes:
- Pi's list of available models, asked of a short-lived Pi process without a session

Provides:
- The model list and the check that a model id is one Pi offers

State:
- The list, kept in memory for the service's lifetime; a failed attempt is not kept

Facts:
- A model added to Pi's configuration shows up only after the service restarts
- A model without reasoning has no thinking levels; the two highest levels exist only where the model's level map names them
- A level the model's map sets to null is not offered

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/wire/serviceLaunch.ts`](../wire/serviceLaunch.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelList`](#interface-ModelList) | class | ×3 | ×5 |  | `packages/harness-bridge/src/pi/service/models.ts:27-48` |

<a id="interface-ModelList"></a>

**`ModelList`** · `packages/harness-bridge/src/pi/service/models.ts:27-48` · class · ×3 files · ×5 uses

```ts
export class ModelList
```
