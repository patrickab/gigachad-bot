# `packages/completion-bridge/src/contract.ts`

Defines what a chat-completion adapter must offer: request and answer shapes, operations and the error type.

It lets genai-host run model calls without depending on the engine behind them. The shapes follow OpenAI's chat-completions JSON as plain values, with fields for Anthropic's signed thinking added.

Provides:
- The operations of an adapter (complete, close) and of the full bridge (also model catalogue, model check, provider quota, reset redemption, and going on after a used-up allowance with its cost report)
- The shape of the Claude accounts and API keys a host supplies to a bridge
- An error that carries the HTTP status of an upstream failure or of a refused request, and the upstream's JSON body where the adapter has it; any other error counts as an internal failure

Invariants:
- Imports nothing: no Pi type leaks in, and HTTP stays with the caller
- A failure before the first chunk rejects, for streams too; a later one is the stream's last value and iterating never throws
- Only the abort signal cancels the upstream call: a caller that stops iterating early must abort it
- Closing ends only what the instance itself started, is idempotent and never throws

Facts:
- The thinking levels are the same values as pi-ai's `ModelThinkingLevel`
- An empty relief means: repeat the call as it was, perhaps on another login by now

## Directory

- [`packages/completion-bridge/src/`](../src.md)

## Imported by

- [`packages/completion-bridge/src/index.ts`](index.ts.md)
- [`packages/completion-bridge/src/pi/apiCreditsExtension.ts`](pi/apiCreditsExtension.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](pi/completions.ts.md)
- [`packages/completion-bridge/src/pi/index.ts`](pi/index.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](pi/models.ts.md)
- [`packages/completion-bridge/src/pi/relief.ts`](pi/relief.ts.md)
- [`packages/completion-bridge/src/pi/request.ts`](pi/request.ts.md)
- [`packages/completion-bridge/src/pi/response.ts`](pi/response.ts.md)
- [`packages/completion-bridge/src/pi/usage.ts`](pi/usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CompletionError`](#interface-CompletionError) | class | ×5 | ×17 | An upstream or request failure with a known HTTP status; any other error is an internal failure. | `packages/completion-bridge/src/contract.ts:184-193` |
| [`Relief`](#interface-Relief) | type | ×4 | ×9 | How a call goes on whose allowance is used up: with the API `key` of `account`, or with `isApiBudget` on the provider's… | `packages/completion-bridge/src/contract.ts:148` |
| [`CompletionRequest`](#interface-CompletionRequest) | type | ×3 | ×6 |  | `packages/completion-bridge/src/contract.ts:47-58` |
| [`ClaudeCredits`](#interface-ClaudeCredits) | interface | ×2 | ×2 | The host's Claude accounts and their API keys. | `packages/completion-bridge/src/contract.ts:152-157` |
| [`Completion`](#interface-Completion) | type | ×2 | ×2 |  | `packages/completion-bridge/src/contract.ts:70-87` |
| [`CompletionChunk`](#interface-CompletionChunk) | type | ×2 | ×11 |  | `packages/completion-bridge/src/contract.ts:92-109` |
| [`CompletionMessage`](#interface-CompletionMessage) | type | ×2 | ×6 |  | `packages/completion-bridge/src/contract.ts:34-40` |
| [`KeySpend`](#interface-KeySpend) | type | ×2 | ×2 | What a call on an account's API key cost; `keySavedAt` as its `Relief` named the key, `isRefused`: Anthropic refused… | `packages/completion-bridge/src/contract.ts:150` |
| [`StreamFailure`](#interface-StreamFailure) | type | ×2 | ×3 | A failure after the first chunk; always the last value of a stream. | `packages/completion-bridge/src/contract.ts:112` |
| [`TokenUsage`](#interface-TokenUsage) | type | ×2 | ×2 |  | `packages/completion-bridge/src/contract.ts:60-66` |
| [`ToolCall`](#interface-ToolCall) | type | ×2 | ×4 |  | `packages/completion-bridge/src/contract.ts:27` |
| [`UsageReport`](#interface-UsageReport) | type | ×2 | ×6 |  | `packages/completion-bridge/src/contract.ts:137` |
| [`Completer`](#interface-Completer) | interface | ×1 | ×1 | Runs completions. Every adapter is one. | `packages/completion-bridge/src/contract.ts:121-131` |
| [`CompletionBridge`](#interface-CompletionBridge) | interface | ×1 | ×1 | Completions plus the catalogue and the quota: what genai-host holds. | `packages/completion-bridge/src/contract.ts:160-181` |
| [`CompletionModel`](#interface-CompletionModel) | type | ×1 | ×1 | One row of `GET /v1/models`. | `packages/completion-bridge/src/contract.ts:9-23` |
| [`CompletionResult`](#interface-CompletionResult) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:114-118` |
| [`CompletionTool`](#interface-CompletionTool) | type | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:42-45` |
| [`FinishReason`](#interface-FinishReason) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:68` |
| [`RESET_RESULTS`](#interface-RESET_RESULTS) | constant | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:141` |
| [`ResetRedemption`](#interface-ResetRedemption) | type | ×1 | ×2 | `requestId` makes a repeated request redeem once. | `packages/completion-bridge/src/contract.ts:140` |
| [`ResetResult`](#interface-ResetResult) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:142` |
| [`ThinkingBlock`](#interface-ThinkingBlock) | type | ×1 | ×2 | LiteLLM's Anthropic convention: signed thinking carried across turns. | `packages/completion-bridge/src/contract.ts:30-32` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×1 | Pi's thinking ladder: the same values as pi-ai's `ModelThinkingLevel`. | `packages/completion-bridge/src/contract.ts:6` |
| [`UsageBody`](#interface-UsageBody) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:138` |
| [`UsageLimit`](#interface-UsageLimit) | type | ×1 | ×4 |  | `packages/completion-bridge/src/contract.ts:134` |
| [`UsageReset`](#interface-UsageReset) | type | ×1 | ×2 | Banked rate-limit resets of a subscription that can be redeemed now. `model`: a model's own weekly limit. | `packages/completion-bridge/src/contract.ts:136` |
| [`UsageWindow`](#interface-UsageWindow) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:133` |
| [`ContentPart`](#interface-ContentPart) | type | ×0 | ×0 |  | `packages/completion-bridge/src/contract.ts:25` |
| [`ToolCallDelta`](#interface-ToolCallDelta) | type | ×0 | ×0 | Deltas of one tool call share an `index`; their `arguments` concatenate to JSON. | `packages/completion-bridge/src/contract.ts:90` |

<a id="interface-CompletionError"></a>

**`CompletionError`** · `packages/completion-bridge/src/contract.ts:184-193` · class · ×5 files · ×17 uses

```ts
export class CompletionError extends Error
```

An upstream or request failure with a known HTTP status; any other error is an internal failure.

<a id="interface-Relief"></a>

**`Relief`** · `packages/completion-bridge/src/contract.ts:148` · type · ×4 files · ×9 uses

```ts
export type Relief
```

How a call goes on whose allowance is used up: with the API `key` of `account`, or with `isApiBudget` on the
provider's API budget, until `until`. Empty: repeat it as it was, perhaps on another login by now.

<a id="interface-CompletionRequest"></a>

**`CompletionRequest`** · `packages/completion-bridge/src/contract.ts:47-58` · type · ×3 files · ×6 uses

```ts
export type CompletionRequest
```

<a id="interface-ClaudeCredits"></a>

**`ClaudeCredits`** · `packages/completion-bridge/src/contract.ts:152-157` · interface · ×2 files · ×2 uses

```ts
export interface ClaudeCredits
```

The host's Claude accounts and their API keys.

<a id="interface-Completion"></a>

**`Completion`** · `packages/completion-bridge/src/contract.ts:70-87` · type · ×2 files · ×2 uses

```ts
export type Completion
```

<a id="interface-CompletionChunk"></a>

**`CompletionChunk`** · `packages/completion-bridge/src/contract.ts:92-109` · type · ×2 files · ×11 uses

```ts
export type CompletionChunk
```

<a id="interface-CompletionMessage"></a>

**`CompletionMessage`** · `packages/completion-bridge/src/contract.ts:34-40` · type · ×2 files · ×6 uses

```ts
export type CompletionMessage
```

<a id="interface-KeySpend"></a>

**`KeySpend`** · `packages/completion-bridge/src/contract.ts:150` · type · ×2 files · ×2 uses

```ts
export type KeySpend
```

What a call on an account's API key cost; `keySavedAt` as its `Relief` named the key, `isRefused`: Anthropic refused the key.

<a id="interface-StreamFailure"></a>

**`StreamFailure`** · `packages/completion-bridge/src/contract.ts:112` · type · ×2 files · ×3 uses

```ts
export type StreamFailure
```

A failure after the first chunk; always the last value of a stream.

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

<a id="interface-UsageReport"></a>

**`UsageReport`** · `packages/completion-bridge/src/contract.ts:137` · type · ×2 files · ×6 uses

```ts
export type UsageReport
```

<a id="interface-Completer"></a>

**`Completer`** · `packages/completion-bridge/src/contract.ts:121-131` · interface · ×1 files · ×1 uses

```ts
export interface Completer
```

Runs completions. Every adapter is one.

<a id="interface-CompletionBridge"></a>

**`CompletionBridge`** · `packages/completion-bridge/src/contract.ts:160-181` · interface · ×1 files · ×1 uses

```ts
export interface CompletionBridge extends Completer
```

Completions plus the catalogue and the quota: what genai-host holds.

<a id="interface-CompletionModel"></a>

**`CompletionModel`** · `packages/completion-bridge/src/contract.ts:9-23` · type · ×1 files · ×1 uses

```ts
export type CompletionModel
```

One row of `GET /v1/models`.

<a id="interface-CompletionResult"></a>

**`CompletionResult`** · `packages/completion-bridge/src/contract.ts:114-118` · type · ×1 files · ×2 uses

```ts
export type CompletionResult
```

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
