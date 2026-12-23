# `packages/completion-bridge/src/pi/usage.ts`

The subscription quota of every configured provider, cached 60 s per `createUsage`.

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
