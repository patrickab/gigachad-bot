# `genai-host/extensions/gateway-provider.ts`

Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys.

It asks genai-host's completion gateway which models exist and offers them to Pi, while the provider keys stay in genai-host. Every thread role loads it through roles/thread.role.md.

Consumes:
- PI_GATEWAY_URL and PI_GATEWAY_TOKEN, set by `export_pi_gateway_environment` in deploy/lib.sh or by the engine bridge
- The gateway's model list, whose rows are defined by packages/completion-bridge

Provides:
- A Pi provider named `gateway` with model ids of the form provider/id

Invariants:
- Once a session starts, each model has one route: gateway models of providers Pi already serves itself are dropped

Facts:
- All models are registered at load and trimmed only at session start, so a resumed thread on a gateway model finds its model again
- Without the variables it does nothing; a model list that fails to load within ten seconds is logged without the token and the thread starts without gateway models
- Costs are reported as zero for every gateway model

## Directory

- [`genai-host/extensions/`](../extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `genai-host/extensions/gateway-provider.ts:49-67` |

<a id="interface-default"></a>

**`default`** · `genai-host/extensions/gateway-provider.ts:49-67` · function · ×0 files · ×0 uses

```ts
export default async function (pi: ExtensionAPI)
```
