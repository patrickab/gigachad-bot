# `genai-host/extensions/gateway-provider.ts`

Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys.

Agent threads run in Pi processes that have no keys for most model providers when the engine's systemd unit started them; an engine that `run.sh` starts itself inherits the keys of ~/.secrets. Every agent role loads this extension; it asks genai-host's completion gateway which models exist and offers them to Pi, while the keys stay in genai-host.

Consumes:
- PI_GATEWAY_URL and PI_GATEWAY_TOKEN, exported by the Pi engine's launcher
- The gateway's model list, whose rows are defined by packages/completion-bridge

Provides:
- A Pi provider named `gateway` with model ids of the form provider/id

Invariants:
- Once a session starts, each model has one route: gateway models of providers Pi already serves itself are dropped

Facts:
- All models are registered at load and trimmed only at session start, so a resumed thread on a gateway model finds its model again
- It fails silently: without the variables, or when the gateway does not answer within ten seconds, the thread starts without gateway models and no message
- Costs are reported as zero for every gateway model
- A model without stated limits gets a 128000-token context and 16384 output tokens

## Directory

- [`genai-host/extensions/`](../extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `genai-host/extensions/gateway-provider.ts:44-65` |

<a id="interface-default"></a>

**`default`** · `genai-host/extensions/gateway-provider.ts:44-65` · function · ×0 files · ×0 uses

```ts
export default async function (pi: ExtensionAPI)
```
