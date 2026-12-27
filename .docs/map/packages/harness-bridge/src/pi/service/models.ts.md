# `packages/harness-bridge/src/pi/service/models.ts`

Knows which models Pi offers, with their context windows and thinking levels.

Consumes:
- Pi's list of available models, asked of a short-lived Pi process without a session that loads the user's agent dir, extensions included

Provides:
- The model list and the check that a model id is one Pi offers
- `close`, which resolves once the latest process asked for the models has ended

State:
- The list, kept in memory for the service's lifetime; a failed attempt is not kept, so the next caller asks again

Facts:
- The user's extensions make up most of that process's start: with `--no-extensions` it answered in about a fifth of the time on the machine measured
- Callers get the list when Pi answers it, while its process is still ending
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
| [`ModelList`](#interface-ModelList) | class | ×3 | ×5 |  | `packages/harness-bridge/src/pi/service/models.ts:29-68` |

<a id="interface-ModelList"></a>

**`ModelList`** · `packages/harness-bridge/src/pi/service/models.ts:29-68` · class · ×3 files · ×5 uses

```ts
export class ModelList
```
