# `packages/harness-bridge/src/pi/service/models.ts`

Lists the models the Pi engine's one harness `pi-bare` offers, asked of a short-lived Pi in the user's agent dir.

The list feeds the service's `harnesses` answer and the model checks of `createSession` and `setModel`. The Pi process it starts loads whatever the user's agent dir loads by itself, and none of a role's extensions.

Consumes:
- Pi RPC `get_available_models` from `pi --mode rpc --no-session --agent-dir <service agentDir>`, cwd the state dir, environment the service process's (`definedValues(process.env)`)
- `ServiceSettings` (agentDir, stateDir, piCommand) from the service

Provides:
- `ModelList.list()`: models with id `<provider>/<id>`, label, contextWindow, thinkingLevels (reasoning models: off..high, plus xhigh/max only where `thinkingLevelMap` maps them, minus levels mapped to null)
- `ModelList.find(id)`: the model or `invalid_input` `Pi offers no model <id>`

Invariants:
- No `--extension` and no `--no-extensions` is passed: only the user's agent dir loads (extensions dir, settings.json packages); pi-host's `gateway-provider.ts` is loaded by role threads' Pi processes, never here, so no `gateway/<provider>/<id>` model appears unless the user's own agent dir loads that extension
- The answer is kept for the service's lifetime; a failed attempt is not kept and rejects `unavailable`

State:
- `models` promise cached in the `ModelList` instance (service lifetime)

Facts:
- On the dev host the list is Pi's native registry (anthropic claude-*, mistral, google, openai, openrouter ...) as `pi --list-models` prints it
- A Claude model id is `anthropic/claude-opus-5-5`; a Mistral one `mistral/mistral-5-0-nano`

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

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
