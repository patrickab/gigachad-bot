# `packages/completion-bridge/src/pi/usage.ts`

Reads how much of the Anthropic and Mistral subscription quotas is used and redeems Anthropic's banked resets.

It feeds the quota part of the bridge, mapping the two providers' different answers to common windows with a used percentage and reset time. Mistral's reading also decides whether a refused Mistral call moves on to the paid API budget.

Consumes:
- Pi's logins: Anthropic's OAuth subscription and Mistral's API key
- Anthropic's undocumented OAuth usage and profile endpoints and its `reset_rate_limits` call; Mistral's `GET /v1/billing/budget`

Provides:
- One report each for Anthropic and Mistral when it has that credential; a login or endpoint that fails gives a report with an error and status instead
- A reading of Mistral alone for refused calls, at most 5 seconds old
- The redeemable resets with Anthropic's report, and their redemption, answered with a known result or a `CompletionError`
- A rejection of a read only when Pi's runtime itself does not start and so no provider can be read

Invariants:
- The full reading is cached 60 seconds, failures included, so that an endpoint answering 429 is not hammered; an explicit refresh bypasses it and a redemption drops it

State:
- The last full reading and the last Mistral reading with their times, in memory per created reader; concurrent calls share a pending read

Facts:
- Requests to Anthropic carry Claude Code's user agent with a fixed version, since resets are offered to Claude Code only
- Mistral's Vibe plan windows and its pay-as-you-go API budget are independent allowances; the Vibe windows come first
- Anthropic answers without the `limits` list are still read through their fixed five-hour and seven-day fields
- Limits with an unknown window or without a numeric percentage are dropped silently
- The reference comment at the top is needed: it carries the helper package's types to consumers that compile this file

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FetchJson`](#interface-FetchJson) | type | ×1 | ×1 |  | `packages/completion-bridge/src/pi/usage.ts:37` |
| [`PostJson`](#interface-PostJson) | type | ×1 | ×1 |  | `packages/completion-bridge/src/pi/usage.ts:38` |
| [`createUsage`](#interface-createUsage) | function | ×1 | ×1 | The quota read with one cache; failures are cached too, so a 429ing endpoint is not hammered. | `packages/completion-bridge/src/pi/usage.ts:202-240` |
| [`mapAnthropicResets`](#interface-mapAnthropicResets) | function | ×0 | ×0 | The grants of Anthropic's usage payload that can be redeemed now. | `packages/completion-bridge/src/pi/usage.ts:87-98` |
| [`mapAnthropicUsage`](#interface-mapAnthropicUsage) | function | ×0 | ×0 | Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label). | `packages/completion-bridge/src/pi/usage.ts:57-74` |
| [`mapMistralUsage`](#interface-mapMistralUsage) | function | ×0 | ×0 | Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the top-level… | `packages/completion-bridge/src/pi/usage.ts:109-126` |

<a id="interface-FetchJson"></a>

**`FetchJson`** · `packages/completion-bridge/src/pi/usage.ts:37` · type · ×1 files · ×1 uses

```ts
export type FetchJson
```

<a id="interface-PostJson"></a>

**`PostJson`** · `packages/completion-bridge/src/pi/usage.ts:38` · type · ×1 files · ×1 uses

```ts
export type PostJson
```

<a id="interface-createUsage"></a>

**`createUsage`** · `packages/completion-bridge/src/pi/usage.ts:202-240` · function · ×1 files · ×1 uses

```ts
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson, postJson: PostJson = postedJson)
```

The quota read with one cache; failures are cached too, so a 429ing endpoint is not hammered.

<a id="interface-mapAnthropicResets"></a>

**`mapAnthropicResets`** · `packages/completion-bridge/src/pi/usage.ts:87-98` · function · ×0 files · ×0 uses

```ts
export function mapAnthropicResets(payload: unknown, now = Date.now()): UsageReset[]
```

The grants of Anthropic's usage payload that can be redeemed now.

<a id="interface-mapAnthropicUsage"></a>

**`mapAnthropicUsage`** · `packages/completion-bridge/src/pi/usage.ts:57-74` · function · ×0 files · ×0 uses

```ts
export function mapAnthropicUsage(payload: unknown): UsageLimit[]
```

Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label).

<a id="interface-mapMistralUsage"></a>

**`mapMistralUsage`** · `packages/completion-bridge/src/pi/usage.ts:109-126` · function · ×0 files · ×0 uses

```ts
export function mapMistralUsage(payload: unknown): UsageLimit[]
```

Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the
top-level percentage is the month fallback), the pay-as-you-go API budget is one `api` window. The two are
independent allowances: requests with `call_source: "vibe_code"` draw on Vibe only, so the Vibe windows lead.
