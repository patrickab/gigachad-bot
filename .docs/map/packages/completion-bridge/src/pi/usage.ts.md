# `packages/completion-bridge/src/pi/usage.ts`

Reads how much of the Anthropic and Mistral subscription quotas is used, cached for 60 seconds.

It feeds the quota part of the bridge: it asks each of these two providers the user is logged in to and maps the different answers to common windows with a used percentage and reset time.

Consumes:
- Pi's logins: Anthropic's OAuth subscription and Mistral's API key
- Anthropic's undocumented `GET /api/oauth/usage` and Mistral's `GET /v1/billing/budget`

Provides:
- One report each for Anthropic and Mistral when it has that credential; a login or endpoint that fails gives a report with an error and status instead
- A rejection only when Pi's runtime itself does not start and so no provider can be read

Invariants:
- Failures are cached like successes, so that an endpoint answering 429 is not hammered; only an explicit refresh bypasses the cache

State:
- The last read and its time, in memory per created reader; concurrent calls share a pending read

Facts:
- Mistral's plan windows and its pay-as-you-go API budget are independent allowances; the plan's come first because the app's requests draw on them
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
| [`FetchJson`](#interface-FetchJson) | type | ×1 | ×1 |  | `packages/completion-bridge/src/pi/usage.ts:19` |
| [`createUsage`](#interface-createUsage) | function | ×1 | ×1 | The quota read with one cache; failures are cached too, so a 429ing endpoint is not hammered. | `packages/completion-bridge/src/pi/usage.ts:125-143` |
| [`mapAnthropicUsage`](#interface-mapAnthropicUsage) | function | ×0 | ×0 | Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label). | `packages/completion-bridge/src/pi/usage.ts:38-55` |
| [`mapMistralUsage`](#interface-mapMistralUsage) | function | ×0 | ×0 | Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the top-level… | `packages/completion-bridge/src/pi/usage.ts:66-83` |

<a id="interface-FetchJson"></a>

**`FetchJson`** · `packages/completion-bridge/src/pi/usage.ts:19` · type · ×1 files · ×1 uses

```ts
export type FetchJson
```

<a id="interface-createUsage"></a>

**`createUsage`** · `packages/completion-bridge/src/pi/usage.ts:125-143` · function · ×1 files · ×1 uses

```ts
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson)
```

The quota read with one cache; failures are cached too, so a 429ing endpoint is not hammered.

<a id="interface-mapAnthropicUsage"></a>

**`mapAnthropicUsage`** · `packages/completion-bridge/src/pi/usage.ts:38-55` · function · ×0 files · ×0 uses

```ts
export function mapAnthropicUsage(payload: unknown): UsageLimit[]
```

Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label).

<a id="interface-mapMistralUsage"></a>

**`mapMistralUsage`** · `packages/completion-bridge/src/pi/usage.ts:66-83` · function · ×0 files · ×0 uses

```ts
export function mapMistralUsage(payload: unknown): UsageLimit[]
```

Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the
top-level percentage is the month fallback), the pay-as-you-go API budget is one `api` window. The two are
independent allowances: requests with `call_source: "vibe_code"` draw on Vibe only, so the Vibe windows lead.
