# `pi-host/src/gateway/request.ts`

OpenAI request -> pi-ai context and stream options.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/openai.ts`](openai.ts.md)

## Imported by

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`streamOptions`](#interface-streamOptions) | function | ×1 | ×1 | Stream options: tool_choice degrades to auto/none, effort is clamped, temperature drops while thinking. | `pi-host/src/gateway/request.ts:160-174` |
| [`toContext`](#interface-toContext) | function | ×1 | ×1 | Translate the OpenAI messages and tools into a pi-ai context for `model`. | `pi-host/src/gateway/request.ts:103-146` |
| [`vibeQuotaPayload`](#interface-vibeQuotaPayload) | function | ×0 | ×0 | Mistral bills a request to the plan's Vibe Code quota instead of the exhausted API budget when its body carries… | `pi-host/src/gateway/request.ts:153-157` |

<a id="interface-streamOptions"></a>

**`streamOptions`** · `pi-host/src/gateway/request.ts:160-174` · function · ×1 files · ×1 uses

```ts
export function streamOptions(body: OpenAIRequest, model: Model<Api>, signal: AbortSignal): ModelsSimpleStreamOptions
```

Stream options: tool_choice degrades to auto/none, effort is clamped, temperature drops while thinking.

<a id="interface-toContext"></a>

**`toContext`** · `pi-host/src/gateway/request.ts:103-146` · function · ×1 files · ×1 uses

```ts
export async function toContext(body: OpenAIRequest, model: Model<Api>, signal: AbortSignal): Promise<Context>
```

Translate the OpenAI messages and tools into a pi-ai context for `model`.

<a id="interface-vibeQuotaPayload"></a>

**`vibeQuotaPayload`** · `pi-host/src/gateway/request.ts:153-157` · function · ×0 files · ×0 uses

```ts
export function vibeQuotaPayload(payload: unknown, model: Model<Api>): unknown
```

Mistral bills a request to the plan's Vibe Code quota instead of the exhausted API budget when its body carries
`metadata.call_source = "vibe_code"`, as the Vibe CLI sends it. The Pi extension `mistral-vibe.ts` does the same
for Pi sessions; gateway calls bypass Pi's extension hooks, so it is set here.
