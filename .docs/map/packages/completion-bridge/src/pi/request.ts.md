# `packages/completion-bridge/src/pi/request.ts`

Completion request -> pi-ai context and stream options.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`streamOptions`](#interface-streamOptions) | function | ×1 | ×1 | Stream options: tool_choice degrades to auto/none, effort is clamped, temperature drops while thinking. | `packages/completion-bridge/src/pi/request.ts:157-171` |
| [`toContext`](#interface-toContext) | function | ×1 | ×1 | Translate the request's messages and tools into a pi-ai context for `model`. | `packages/completion-bridge/src/pi/request.ts:100-143` |
| [`vibeQuotaPayload`](#interface-vibeQuotaPayload) | function | ×0 | ×0 | Mistral bills a request to the plan's Vibe Code quota instead of the exhausted API budget when its body carries… | `packages/completion-bridge/src/pi/request.ts:150-154` |

<a id="interface-streamOptions"></a>

**`streamOptions`** · `packages/completion-bridge/src/pi/request.ts:157-171` · function · ×1 files · ×1 uses

```ts
export function streamOptions(request: CompletionRequest, model: Model<Api>, signal: AbortSignal): ModelsSimpleStreamOptions
```

Stream options: tool_choice degrades to auto/none, effort is clamped, temperature drops while thinking.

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
