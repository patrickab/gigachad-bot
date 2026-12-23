# `pi-host/extensions/gateway-provider.ts`

Pi extension that registers provider `gateway`, pi-host's completion gateway, in a role thread's Pi process.

Lets a thread reach models of providers it holds no credentials for. Role threads load it (listed under `harness.pi-bare.extensions` in role files); the Pi engine service passes `PI_GATEWAY_URL` / `PI_GATEWAY_TOKEN` to its children (run-pi-engine.sh, export_pi_gateway_environment in deploy/lib.sh).

Consumes:
- `PI_GATEWAY_URL` (pi-host `/v1`) and `PI_GATEWAY_TOKEN` (gateway-only token); without either the extension does nothing
- `GET <PI_GATEWAY_URL>/models` rows `{id: <provider>/<model>, owned_by: <provider>, name, context_window, max_tokens, input, reasoning}` (pi-host `src/gateway/models.ts` `modelsBody`)

Provides:
- Provider `gateway` with one model per gateway row, model id = the gateway id, so Pi's own slug is `gateway/<provider>/<model>` (e.g. `gateway/anthropic/claude-opus-5-5`)
- At `session_start` drops every gateway model whose `owned_by` provider the child already has credentials for (its Anthropic login, ollama, any provider with auth in the linked `auth.json`), so each model has one route

Invariants:
- Registered at extension load with all models, so a resumed session on a gateway model restores it
- The Pi engine's `ModelList` (a short-lived Pi with no role extensions) does not see this provider, so `createSession`/`setModel` with a `gateway/...` id reject `invalid_input` on the Pi engine unless the user's agent dir loads this extension itself

## Directory

- [`pi-host/extensions/`](../extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `pi-host/extensions/gateway-provider.ts:44-65` |

<a id="interface-default"></a>

**`default`** · `pi-host/extensions/gateway-provider.ts:44-65` · function · ×0 files · ×0 uses

```ts
export default async function (pi: ExtensionAPI)
```
