# `src/pi/service/models.ts`

Lists the models Pi offers, with thinking levels derived per model, by asking a short-lived Pi process.

Starts `pi --mode rpc --no-session` with the user's agent dir, sends `get_available_models`, closes the process and caches the answer for the service's lifetime (a failed attempt is retried). Thinking levels are derived from each model's `reasoning` and `thinkingLevelMap` as Pi's own supported-level rule does, except that a non-reasoning model lists none.

Consumes:
- PiProcess.start/request/close
- definedValues of launch.ts for the process environment
- Pi `get_available_models` models: provider, id, name, contextWindow, reasoning, thinkingLevelMap
- ServiceSettings piCommand, agentDir, stateDir

Provides:
- ModelList.list and find; model ids `<provider>/<id>`

Invariants:
- xhigh and max are offered only when thinkingLevelMap maps them to a non-null value; a level mapped to null is hidden
- `list` rejects `unavailable` when Pi cannot be asked

Facts:
- Declares its own PiAvailableModel shape (8 lines)
- Starts a process of its own outside LiveSession

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/launch.ts`](../launch.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)

## Imported by

- [`src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelList`](#interface-ModelList) | class | ×3 | ×5 |  | `src/pi/service/models.ts:27-48` |

<a id="interface-ModelList"></a>

**`ModelList`** · `src/pi/service/models.ts:27-48` · class · ×3 files · ×5 uses

```ts
export class ModelList
```
