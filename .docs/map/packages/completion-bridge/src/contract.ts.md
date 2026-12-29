# `packages/completion-bridge/src/contract.ts`

Defines what a chat-completion adapter must offer: request and answer shapes, operations and the error type.

It lets genai-host run model calls without depending on the engine behind them. The shapes follow OpenAI's chat-completions JSON as plain values, with fields added for Anthropic's signed thinking and for what a call cost.

Provides:
- The one operation of a completion caller (complete) and those of the full bridge (also model catalogue, model check, provider quota, reset redemption, and going on after a used-up allowance with its cost report)
- The shape of the Claude accounts and API keys a host supplies to a bridge
- Token usage of an answer, with the call's cost in dollars (`cost_usd`) where the adapter counts it
- An error that carries the HTTP status of an upstream failure or of a refused request, without the upstream's own error body; any other error counts as an internal failure

Invariants:
- Imports nothing: no Pi type leaks in, and HTTP stays with the caller
- A failure before the first chunk rejects, for streams too; a later one is the stream's last value and iterating never throws
- Only the abort signal cancels the upstream call: a caller that stops iterating early must abort it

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
| [`CompletionError`](#interface-CompletionError) | class | ×4 | ×16 | An upstream or request failure with a known HTTP status; any other error is an internal failure. | `packages/completion-bridge/src/contract.ts:180-187` |
| [`Relief`](#interface-Relief) | type | ×4 | ×9 | How a call goes on whose allowance is used up: with the API `key` of `account`, or with `isApiBudget` on the provider's… | `packages/completion-bridge/src/contract.ts:146` |
| [`ClaudeCredits`](#interface-ClaudeCredits) | interface | ×2 | ×2 |  | `packages/completion-bridge/src/contract.ts:149-154` |
| [`CompletionRequest`](#interface-CompletionRequest) | type | ×2 | ×3 |  | `packages/completion-bridge/src/contract.ts:46-57` |
| [`KeySpend`](#interface-KeySpend) | type | ×2 | ×2 | What a call on an account's API key cost; `keySavedAt` as its `Relief` named the key, `isRefused`: Anthropic refused… | `packages/completion-bridge/src/contract.ts:148` |
| [`UsageReport`](#interface-UsageReport) | type | ×2 | ×6 |  | `packages/completion-bridge/src/contract.ts:135` |
| [`Completion`](#interface-Completion) | type | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:71-88` |
| [`CompletionBridge`](#interface-CompletionBridge) | interface | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:156-177` |
| [`CompletionChunk`](#interface-CompletionChunk) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:93-110` |
| [`CompletionMessage`](#interface-CompletionMessage) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:33-39` |
| [`CompletionModel`](#interface-CompletionModel) | type | ×1 | ×1 | One row of `GET /v1/models`. | `packages/completion-bridge/src/contract.ts:8-22` |
| [`CompletionResult`](#interface-CompletionResult) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:115-119` |
| [`FinishReason`](#interface-FinishReason) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:69` |
| [`RESET_RESULTS`](#interface-RESET_RESULTS) | constant | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:139` |
| [`ResetRedemption`](#interface-ResetRedemption) | type | ×1 | ×2 | A repeated `requestId` redeems once. | `packages/completion-bridge/src/contract.ts:138` |
| [`ResetResult`](#interface-ResetResult) | type | ×1 | ×2 |  | `packages/completion-bridge/src/contract.ts:140` |
| [`StreamFailure`](#interface-StreamFailure) | type | ×1 | ×1 | A failure after the first chunk; always the last value of a stream. | `packages/completion-bridge/src/contract.ts:113` |
| [`ThinkingBlock`](#interface-ThinkingBlock) | type | ×1 | ×1 | Anthropic's signed thinking, carried across turns. | `packages/completion-bridge/src/contract.ts:29-31` |
| [`TokenUsage`](#interface-TokenUsage) | type | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:59-67` |
| [`ToolCall`](#interface-ToolCall) | type | ×1 | ×1 |  | `packages/completion-bridge/src/contract.ts:26` |
| [`UsageBody`](#interface-UsageBody) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:136` |
| [`UsageLimit`](#interface-UsageLimit) | type | ×1 | ×4 |  | `packages/completion-bridge/src/contract.ts:132` |
| [`UsageReset`](#interface-UsageReset) | type | ×1 | ×2 | Banked rate-limit resets of a subscription that can be redeemed now. `model`: a model's own weekly limit. | `packages/completion-bridge/src/contract.ts:134` |
| [`UsageWindow`](#interface-UsageWindow) | type | ×1 | ×3 |  | `packages/completion-bridge/src/contract.ts:131` |
| [`Completer`](#interface-Completer) | interface | ×0 | ×0 |  | `packages/completion-bridge/src/contract.ts:121-129` |
| [`CompletionTool`](#interface-CompletionTool) | type | ×0 | ×0 |  | `packages/completion-bridge/src/contract.ts:41-44` |
| [`ContentPart`](#interface-ContentPart) | type | ×0 | ×0 |  | `packages/completion-bridge/src/contract.ts:24` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×0 | ×0 | The values of pi-ai's `ModelThinkingLevel`. | `packages/completion-bridge/src/contract.ts:5` |
| [`ToolCallDelta`](#interface-ToolCallDelta) | type | ×0 | ×0 | Deltas of one tool call share an `index`; their `arguments` concatenate to JSON. | `packages/completion-bridge/src/contract.ts:91` |

<a id="interface-CompletionError"></a>

**`CompletionError`** · `packages/completion-bridge/src/contract.ts:180-187` · class · ×4 files · ×16 uses

```ts
export class CompletionError extends Error
```

An upstream or request failure with a known HTTP status; any other error is an internal failure.

<a id="interface-Relief"></a>

**`Relief`** · `packages/completion-bridge/src/contract.ts:146` · type · ×4 files · ×9 uses

```ts
export type Relief
```

How a call goes on whose allowance is used up: with the API `key` of `account`, or with `isApiBudget` on the
provider's API budget, until `until`. Empty: repeat it as it was, perhaps on another login by now.

<a id="interface-ClaudeCredits"></a>

**`ClaudeCredits`** · `packages/completion-bridge/src/contract.ts:149-154` · interface · ×2 files · ×2 uses

```ts
export interface ClaudeCredits
```

<a id="interface-CompletionRequest"></a>

**`CompletionRequest`** · `packages/completion-bridge/src/contract.ts:46-57` · type · ×2 files · ×3 uses

```ts
export type CompletionRequest
```

<a id="interface-KeySpend"></a>

**`KeySpend`** · `packages/completion-bridge/src/contract.ts:148` · type · ×2 files · ×2 uses

```ts
export type KeySpend
```

What a call on an account's API key cost; `keySavedAt` as its `Relief` named the key, `isRefused`: Anthropic refused the key.

<a id="interface-UsageReport"></a>

**`UsageReport`** · `packages/completion-bridge/src/contract.ts:135` · type · ×2 files · ×6 uses

```ts
export type UsageReport
```

<a id="interface-Completion"></a>

**`Completion`** · `packages/completion-bridge/src/contract.ts:71-88` · type · ×1 files · ×1 uses

```ts
export type Completion
```

<a id="interface-CompletionBridge"></a>

**`CompletionBridge`** · `packages/completion-bridge/src/contract.ts:156-177` · interface · ×1 files · ×1 uses

```ts
export interface CompletionBridge extends Completer
```

<a id="interface-CompletionChunk"></a>

**`CompletionChunk`** · `packages/completion-bridge/src/contract.ts:93-110` · type · ×1 files · ×3 uses

```ts
export type CompletionChunk
```

<a id="interface-CompletionMessage"></a>

**`CompletionMessage`** · `packages/completion-bridge/src/contract.ts:33-39` · type · ×1 files · ×3 uses

```ts
export type CompletionMessage
```

<a id="interface-CompletionModel"></a>

**`CompletionModel`** · `packages/completion-bridge/src/contract.ts:8-22` · type · ×1 files · ×1 uses

```ts
export type CompletionModel
```

One row of `GET /v1/models`.

<a id="interface-CompletionResult"></a>

**`CompletionResult`** · `packages/completion-bridge/src/contract.ts:115-119` · type · ×1 files · ×2 uses

```ts
export type CompletionResult
```

<a id="interface-FinishReason"></a>

**`FinishReason`** · `packages/completion-bridge/src/contract.ts:69` · type · ×1 files · ×2 uses

```ts
export type FinishReason
```

<a id="interface-RESET_RESULTS"></a>

**`RESET_RESULTS`** · `packages/completion-bridge/src/contract.ts:139` · constant · ×1 files · ×1 uses

```ts
export const RESET_RESULTS
```

<a id="interface-ResetRedemption"></a>

**`ResetRedemption`** · `packages/completion-bridge/src/contract.ts:138` · type · ×1 files · ×2 uses

```ts
export type ResetRedemption
```

A repeated `requestId` redeems once.

<a id="interface-ResetResult"></a>

**`ResetResult`** · `packages/completion-bridge/src/contract.ts:140` · type · ×1 files · ×2 uses

```ts
export type ResetResult
```

<a id="interface-StreamFailure"></a>

**`StreamFailure`** · `packages/completion-bridge/src/contract.ts:113` · type · ×1 files · ×1 uses

```ts
export type StreamFailure
```

A failure after the first chunk; always the last value of a stream.

<a id="interface-ThinkingBlock"></a>

**`ThinkingBlock`** · `packages/completion-bridge/src/contract.ts:29-31` · type · ×1 files · ×1 uses

```ts
export type ThinkingBlock
```

Anthropic's signed thinking, carried across turns.

<a id="interface-TokenUsage"></a>

**`TokenUsage`** · `packages/completion-bridge/src/contract.ts:59-67` · type · ×1 files · ×1 uses

```ts
export type TokenUsage
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/completion-bridge/src/contract.ts:26` · type · ×1 files · ×1 uses

```ts
export type ToolCall
```

<a id="interface-UsageBody"></a>

**`UsageBody`** · `packages/completion-bridge/src/contract.ts:136` · type · ×1 files · ×3 uses

```ts
export type UsageBody
```

<a id="interface-UsageLimit"></a>

**`UsageLimit`** · `packages/completion-bridge/src/contract.ts:132` · type · ×1 files · ×4 uses

```ts
export type UsageLimit
```

<a id="interface-UsageReset"></a>

**`UsageReset`** · `packages/completion-bridge/src/contract.ts:134` · type · ×1 files · ×2 uses

```ts
export type UsageReset
```

Banked rate-limit resets of a subscription that can be redeemed now. `model`: a model's own weekly limit.

<a id="interface-UsageWindow"></a>

**`UsageWindow`** · `packages/completion-bridge/src/contract.ts:131` · type · ×1 files · ×3 uses

```ts
export type UsageWindow
```

<a id="interface-Completer"></a>

**`Completer`** · `packages/completion-bridge/src/contract.ts:121-129` · interface · ×0 files · ×0 uses

```ts
export interface Completer
```

<a id="interface-CompletionTool"></a>

**`CompletionTool`** · `packages/completion-bridge/src/contract.ts:41-44` · type · ×0 files · ×0 uses

```ts
export type CompletionTool
```

<a id="interface-ContentPart"></a>

**`ContentPart`** · `packages/completion-bridge/src/contract.ts:24` · type · ×0 files · ×0 uses

```ts
export type ContentPart
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/completion-bridge/src/contract.ts:5` · type · ×0 files · ×0 uses

```ts
export type ThinkingLevel
```

The values of pi-ai's `ModelThinkingLevel`.

<a id="interface-ToolCallDelta"></a>

**`ToolCallDelta`** · `packages/completion-bridge/src/contract.ts:91` · type · ×0 files · ×0 uses

```ts
export type ToolCallDelta
```

Deltas of one tool call share an `index`; their `arguments` concatenate to JSON.
