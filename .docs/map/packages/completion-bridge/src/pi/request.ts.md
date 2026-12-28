# `packages/completion-bridge/src/pi/request.ts`

Translates an OpenAI-style chat request into the messages, tools and options Pi's model library expects.

It is the inbound half of the Pi adapter's mapping. It carries messages, images, tool calls with their results and signed thinking over, and adapts options that a provider would refuse.

Consumes:
- The request as it came from an unvalidated body, the resolved model and the relief the call runs under
- The network, for images given as a plain URL instead of a data URL

Provides:
- The context and stream options of one pi-ai call; messages that are no array, an unknown role, tool call arguments that are no JSON and an image URL that answers an error reject with status 400, other malformed fields with an error that carries no status

Invariants:
- Earlier assistant messages are marked as coming from the target model: pi-ai drops signed thinking blocks of other models
- Temperature is left out while the model thinks, because Anthropic rejects the two together

Facts:
- Every `tool_choice` except `none` becomes `auto`, so a forced tool is not enforced
- System messages at the start form the system prompt, later ones stay in place as system messages
- Mistral requests carry `metadata.call_source = "vibe_code"`, which bills them to the plan's quota, except under an API-budget relief; set here because the bridge's calls run no Pi extension
- A relief's API key replaces the login for that call
- The reasoning level is clamped to what the model supports

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`streamOptions`](#interface-streamOptions) | function | ×1 | ×1 | `tool_choice` degrades to auto or none, the effort to what the model has, and thinking drops the temperature. | `packages/completion-bridge/src/pi/request.ts:147-167` |
| [`toContext`](#interface-toContext) | function | ×1 | ×1 |  | `packages/completion-bridge/src/pi/request.ts:96-137` |
| [`vibeQuotaPayload`](#interface-vibeQuotaPayload) | function | ×0 | ×0 | Bills a Mistral call to the plan's Vibe quota; set here because the bridge's calls run no Pi extension | `packages/completion-bridge/src/pi/request.ts:140-144` |

<a id="interface-streamOptions"></a>

**`streamOptions`** · `packages/completion-bridge/src/pi/request.ts:147-167` · function · ×1 files · ×1 uses

```ts
export function streamOptions(
  request: CompletionRequest,
  model: Model<Api>,
  signal: AbortSignal,
  relief: Relief = {},
): ModelsSimpleStreamOptions
```

`tool_choice` degrades to auto or none, the effort to what the model has, and thinking drops the temperature.

<a id="interface-toContext"></a>

**`toContext`** · `packages/completion-bridge/src/pi/request.ts:96-137` · function · ×1 files · ×1 uses

```ts
export async function toContext(request: CompletionRequest, model: Model<Api>, signal: AbortSignal): Promise<Context>
```

<a id="interface-vibeQuotaPayload"></a>

**`vibeQuotaPayload`** · `packages/completion-bridge/src/pi/request.ts:140-144` · function · ×0 files · ×0 uses

```ts
export function vibeQuotaPayload(payload: unknown, model: Model<Api>): unknown
```

Bills a Mistral call to the plan's Vibe quota; set here because the bridge's calls run no Pi extension
