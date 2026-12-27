# `packages/completion-bridge/src/contract.ts`

Defines what every chat-completion adapter must offer: request and answer shapes, operations and the error type.

It lets genai-host run model calls without knowing which engine (Pi's SDK or the OMP gateway) answers. The shapes follow OpenAI's chat-completions JSON as plain values, with LiteLLM's convention for signed Anthropic thinking added.

Provides:
- The operations of an adapter (complete, close) and of the full bridge (also model catalogue, model check, provider quota)
- An error that carries the HTTP status of an upstream failure or of a refused request, and the upstream's JSON body where the adapter has it (the OMP one); any other error counts as an internal failure

Invariants:
- Imports nothing: no Pi or OMP type leaks in, and HTTP, SSE and `[DONE]` stay with the caller
- A failure before the first chunk rejects, for streams too; a later one is the stream's last value and iterating never throws
- Only the abort signal cancels the upstream call: a caller that stops iterating early must abort it
- Closing ends only what the instance itself started, is idempotent and never throws

Facts:
- The types are not exhaustive: fields they do not name pass through a forwarding adapter and must not be stripped
- The OMP adapter deviates for refused streams: the refusal arrives as a stream failure without a status, not as a rejection
- The thinking levels must stay the same values as pi-ai's own ladder

## Directory

- [`packages/completion-bridge/src/`](../src.md)

## Imported by

- [`packages/completion-bridge/src/index.ts`](index.ts.md)
- [`packages/completion-bridge/src/omp/chunks.ts`](omp/chunks.ts.md)
- [`packages/completion-bridge/src/omp/index.ts`](omp/index.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](pi/completions.ts.md)
- [`packages/completion-bridge/src/pi/index.ts`](pi/index.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](pi/models.ts.md)
- [`packages/completion-bridge/src/pi/request.ts`](pi/request.ts.md)
- [`packages/completion-bridge/src/pi/response.ts`](pi/response.ts.md)
- [`packages/completion-bridge/src/pi/usage.ts`](pi/usage.ts.md)
- [`packages/completion-bridge/src/route.ts`](route.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CompletionError`](#interface-CompletionError) | class | ×6 | ×18 | An upstream or request failure with a known HTTP status; any other error is an internal failure. | `packages/completion-bridge/src/contract.ts:160-169` |
| [`Completer`](#interface-Completer) | interface | ×3 | ×3 | Runs completions. Every adapter is one. | `packages/completion-bridge/src/contract.ts:121-131` |
| [`CompletionChunk`](#interface-CompletionChunk) | type | ×3 | ×13 |  | `packages/completion-bridge/src/contract.ts:92-109` |
| [`CompletionRequest`](#interface-CompletionRequest) | type | ×3 | ×6 |  | `packages/completion-bridge/src/contract.ts:47-58` |
| [`StreamFailure`](#interface-StreamFailure) | type | ×3 | ×5 | A failure after the first chunk; always the last value of a stream. | `packages/completion-bridge/src/contract.ts:112` |
| [`Completion`](#interface-Completion) | type | ×2 | ×2 |  | `packages/completion-bridge/src/contract.ts:70-87` |
| [`CompletionBridge`](#interface-CompletionBridge) | interface | ×2 | ×3 | Completions plus the catalogue and the quota: what genai-host holds. | `packages/completion-bridge/src/contract.ts:145-157` |
| [`CompletionMessage`](#interface-CompletionMessage) | type | ×2 | ×6 |  | `packages/completion-bridge/src/contract.ts:34-40` |
| [`CompletionResult`](#interface-CompletionResult) | type | ×2 | ×2 |  | `packages/completion-bridge/src/contract.ts:114-118` |
| [`TokenUsage`](#interface-TokenUsage) | type | ×2 | ×2 |  | `packages/completion-bridge/src/contract.ts:60-66` |
| [`ToolCall`](#interface-ToolCall) | type | ×2 | ×4 |  | `packages/completion-bridge/src/contract.ts:27` |
| [`CompletionModel`](#interface-CompletionModel) | type | ×1 | ×1 | One row of `GET /v1/models`. | `packages/completion-bridge/src/contract.ts:9-23` |
| [`CompletionTool`](#interface-CompletionTool) | type | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:42-45` |
| [`FinishReason`](#interface-FinishReason) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:68` |
| [`RESET_RESULTS`](#interface-RESET_RESULTS) | constant | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:141` |
| [`ResetRedemption`](#interface-ResetRedemption) | type | ×1 | ×2 | `requestId` makes a repeated request redeem once. | `packages/completion-bridge/src/contract.ts:140` |
| [`ResetResult`](#interface-ResetResult) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:142` |
| [`ThinkingBlock`](#interface-ThinkingBlock) | type | ×1 | ×2 | LiteLLM's Anthropic convention: signed thinking carried across turns. | `packages/completion-bridge/src/contract.ts:30-32` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×1 | Pi's thinking ladder: the same values as pi-ai's `ModelThinkingLevel`. | `packages/completion-bridge/src/contract.ts:6` |
| [`UsageBody`](#interface-UsageBody) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:138` |
| [`UsageLimit`](#interface-UsageLimit) | type | ×1 | ×4 |  | `packages/completion-bridge/src/contract.ts:134` |
| [`UsageReport`](#interface-UsageReport) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:137` |
| [`UsageReset`](#interface-UsageReset) | type | ×1 | ×2 | Banked rate-limit resets of a subscription that can be redeemed now. `model`: a model's own weekly limit. | `packages/completion-bridge/src/contract.ts:136` |
| [`UsageWindow`](#interface-UsageWindow) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:133` |
| [`ContentPart`](#interface-ContentPart) | type | ×0 | ×0 |  | `packages/completion-bridge/src/contract.ts:25` |
| [`ToolCallDelta`](#interface-ToolCallDelta) | type | ×0 | ×0 | Deltas of one tool call share an `index`; their `arguments` concatenate to JSON. | `packages/completion-bridge/src/contract.ts:90` |

<a id="interface-CompletionError"></a>

**`CompletionError`** · `packages/completion-bridge/src/contract.ts:160-169` · class · ×6 files · ×18 uses

```ts
export class CompletionError extends Error
```

An upstream or request failure with a known HTTP status; any other error is an internal failure.

<a id="interface-Completer"></a>

**`Completer`** · `packages/completion-bridge/src/contract.ts:121-131` · interface · ×3 files · ×3 uses

```ts
export interface Completer
```

Runs completions. Every adapter is one.

<a id="interface-CompletionChunk"></a>

**`CompletionChunk`** · `packages/completion-bridge/src/contract.ts:92-109` · type · ×3 files · ×13 uses

```ts
export type CompletionChunk
```

<a id="interface-CompletionRequest"></a>

**`CompletionRequest`** · `packages/completion-bridge/src/contract.ts:47-58` · type · ×3 files · ×6 uses

```ts
export type CompletionRequest
```

<a id="interface-StreamFailure"></a>

**`StreamFailure`** · `packages/completion-bridge/src/contract.ts:112` · type · ×3 files · ×5 uses

```ts
export type StreamFailure
```

A failure after the first chunk; always the last value of a stream.

<a id="interface-Completion"></a>

**`Completion`** · `packages/completion-bridge/src/contract.ts:70-87` · type · ×2 files · ×2 uses

```ts
export type Completion
```

<a id="interface-CompletionBridge"></a>

**`CompletionBridge`** · `packages/completion-bridge/src/contract.ts:145-157` · interface · ×2 files · ×3 uses

```ts
export interface CompletionBridge extends Completer
```

Completions plus the catalogue and the quota: what genai-host holds.

<a id="interface-CompletionMessage"></a>

**`CompletionMessage`** · `packages/completion-bridge/src/contract.ts:34-40` · type · ×2 files · ×6 uses

```ts
export type CompletionMessage
```

<a id="interface-CompletionResult"></a>

**`CompletionResult`** · `packages/completion-bridge/src/contract.ts:114-118` · type · ×2 files · ×2 uses

```ts
export type CompletionResult
```

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `packages/completion-bridge/src/contract.ts:60-66` · type · ×2 files · ×2 uses

```ts
export type TokenUsage
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/completion-bridge/src/contract.ts:27` · type · ×2 files · ×4 uses

```ts
export type ToolCall
```

<a id="interface-CompletionModel"></a>

**`CompletionModel`** · `packages/completion-bridge/src/contract.ts:9-23` · type · ×1 files · ×1 uses

```ts
export type CompletionModel
```

One row of `GET /v1/models`.

<a id="interface-CompletionTool"></a>

**`CompletionTool`** · `packages/completion-bridge/src/contract.ts:42-45` · type · ×1 files · ×1 uses

```ts
export type CompletionTool
```

<a id="interface-FinishReason"></a>

**`FinishReason`** · `packages/completion-bridge/src/contract.ts:68` · type · ×1 files · ×2 uses

```ts
export type FinishReason
```

<a id="interface-RESET_RESULTS"></a>

**`RESET_RESULTS`** · `packages/completion-bridge/src/contract.ts:141` · constant · ×1 files · ×1 uses

```ts
export const RESET_RESULTS
```

<a id="interface-ResetRedemption"></a>

**`ResetRedemption`** · `packages/completion-bridge/src/contract.ts:140` · type · ×1 files · ×2 uses

```ts
export type ResetRedemption
```

`requestId` makes a repeated request redeem once.

<a id="interface-ResetResult"></a>

**`ResetResult`** · `packages/completion-bridge/src/contract.ts:142` · type · ×1 files · ×2 uses

```ts
export type ResetResult
```

<a id="interface-ThinkingBlock"></a>

**`ThinkingBlock`** · `packages/completion-bridge/src/contract.ts:30-32` · type · ×1 files · ×2 uses

```ts
export type ThinkingBlock
```

LiteLLM's Anthropic convention: signed thinking carried across turns.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/completion-bridge/src/contract.ts:6` · type · ×1 files · ×1 uses

```ts
export type ThinkingLevel
```

Pi's thinking ladder: the same values as pi-ai's `ModelThinkingLevel`.

<a id="interface-UsageBody"></a>

**`UsageBody`** · `packages/completion-bridge/src/contract.ts:138` · type · ×1 files · ×3 uses

```ts
export type UsageBody
```

<a id="interface-UsageLimit"></a>

**`UsageLimit`** · `packages/completion-bridge/src/contract.ts:134` · type · ×1 files · ×4 uses

```ts
export type UsageLimit
```

<a id="interface-UsageReport"></a>

**`UsageReport`** · `packages/completion-bridge/src/contract.ts:137` · type · ×1 files · ×3 uses

```ts
export type UsageReport
```

<a id="interface-UsageReset"></a>

**`UsageReset`** · `packages/completion-bridge/src/contract.ts:136` · type · ×1 files · ×2 uses

```ts
export type UsageReset
```

Banked rate-limit resets of a subscription that can be redeemed now. `model`: a model's own weekly limit.

<a id="interface-UsageWindow"></a>

**`UsageWindow`** · `packages/completion-bridge/src/contract.ts:133` · type · ×1 files · ×3 uses

```ts
export type UsageWindow
```

<a id="interface-ContentPart"></a>

**`ContentPart`** · `packages/completion-bridge/src/contract.ts:25` · type · ×0 files · ×0 uses

```ts
export type ContentPart
```

<a id="interface-ToolCallDelta"></a>

**`ToolCallDelta`** · `packages/completion-bridge/src/contract.ts:90` · type · ×0 files · ×0 uses

```ts
export type ToolCallDelta
```

Deltas of one tool call share an `index`; their `arguments` concatenate to JSON.
