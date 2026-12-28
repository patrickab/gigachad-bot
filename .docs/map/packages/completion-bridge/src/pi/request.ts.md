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
| [`streamOptions`](#interface-streamOptions) | function | ×1 | ×1 | Stream options: with `relief` the call runs on its API key or API budget; tool_choice degrades to auto/none, effort is… | `packages/completion-bridge/src/pi/request.ts:157-177` |
| [`toContext`](#interface-toContext) | function | ×1 | ×1 | Translate the request's messages and tools into a pi-ai context for `model`. | `packages/completion-bridge/src/pi/request.ts:100-143` |
| [`vibeQuotaPayload`](#interface-vibeQuotaPayload) | function | ×0 | ×0 | Mistral bills a request to the plan's Vibe Code quota instead of the exhausted API budget when its body carries… | `packages/completion-bridge/src/pi/request.ts:150-154` |

<a id="interface-streamOptions"></a>

**`streamOptions`** · `packages/completion-bridge/src/pi/request.ts:157-177` · function · ×1 files · ×1 uses

```ts
export function streamOptions(
  request: CompletionRequest,
  model: Model<Api>,
  signal: AbortSignal,
  relief: Relief = {},
): ModelsSimpleStreamOptions
```

Stream options: with `relief` the call runs on its API key or API budget; tool_choice degrades to auto/none, effort is clamped, temperature drops while thinking.

<a id="interface-toContext"></a>

**`toContext`** · `packages/completion-bridge/src/pi/request.ts:100-143` · function · ×1 files · ×1 uses

```ts
export async function toContext(request: CompletionRequest, model: Model<Api>, signal: AbortSignal): Promise<Context>
```

Translate the request's messages and tools into a pi-ai context for `model`.

<a id="interface-vibeQuotaPayload"></a>

**`vibeQuotaPayload`** · `packages/completion-bridge/src/pi/request.ts:150-154` · function · ×0 files · ×0 uses

```ts
export function vibeQuotaPayload(payload: unknown, model: Model<Api>): unknown
```

Mistral bills a request to the plan's Vibe Code quota instead of the exhausted API budget when its body carries
`metadata.call_source = "vibe_code"`, as the Vibe CLI sends it. The Pi extension `mistral-vibe.ts` does the same
for Pi sessions; the bridge's calls bypass Pi's extension hooks, so it is set here.
