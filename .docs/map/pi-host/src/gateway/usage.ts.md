# `pi-host/src/gateway/usage.ts`

`GET /usage`: the subscription quota of every configured provider, cached process-wide for 60 s.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/openai.ts`](openai.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FetchJson`](#interface-FetchJson) | type | ×1 | ×1 |  | `pi-host/src/gateway/usage.ts:25` |
| [`createUsage`](#interface-createUsage) | function | ×1 | ×1 | A `/usage` handler with one cache; failures are cached too, so a 429ing endpoint is not hammered. | `pi-host/src/gateway/usage.ts:124-148` |
| [`UsageBody`](#interface-UsageBody) | type | ×0 | ×0 |  | `pi-host/src/gateway/usage.ts:24` |
| [`UsageLimit`](#interface-UsageLimit) | type | ×0 | ×0 |  | `pi-host/src/gateway/usage.ts:22` |
| [`UsageReport`](#interface-UsageReport) | type | ×0 | ×0 |  | `pi-host/src/gateway/usage.ts:23` |
| [`UsageWindow`](#interface-UsageWindow) | type | ×0 | ×0 |  | `pi-host/src/gateway/usage.ts:21` |
| [`mapAnthropicUsage`](#interface-mapAnthropicUsage) | function | ×0 | ×0 | Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label). | `pi-host/src/gateway/usage.ts:38-55` |
| [`mapMistralUsage`](#interface-mapMistralUsage) | function | ×0 | ×0 | Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the top-level… | `pi-host/src/gateway/usage.ts:66-83` |

<a id="interface-FetchJson"></a>

**`FetchJson`** · `pi-host/src/gateway/usage.ts:25` · type · ×1 files · ×1 uses

```ts
export type FetchJson
```

<a id="interface-createUsage"></a>

**`createUsage`** · `pi-host/src/gateway/usage.ts:124-148` · function · ×1 files · ×1 uses

```ts
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson)
```

A `/usage` handler with one cache; failures are cached too, so a 429ing endpoint is not hammered.

<a id="interface-UsageBody"></a>

**`UsageBody`** · `pi-host/src/gateway/usage.ts:24` · type · ×0 files · ×0 uses

```ts
export type UsageBody
```

<a id="interface-UsageLimit"></a>

**`UsageLimit`** · `pi-host/src/gateway/usage.ts:22` · type · ×0 files · ×0 uses

```ts
export type UsageLimit
```

<a id="interface-UsageReport"></a>

**`UsageReport`** · `pi-host/src/gateway/usage.ts:23` · type · ×0 files · ×0 uses

```ts
export type UsageReport
```

<a id="interface-UsageWindow"></a>

**`UsageWindow`** · `pi-host/src/gateway/usage.ts:21` · type · ×0 files · ×0 uses

```ts
export type UsageWindow
```

<a id="interface-mapAnthropicUsage"></a>

**`mapAnthropicUsage`** · `pi-host/src/gateway/usage.ts:38-55` · function · ×0 files · ×0 uses

```ts
export function mapAnthropicUsage(payload: unknown): UsageLimit[]
```

Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label).

<a id="interface-mapMistralUsage"></a>

**`mapMistralUsage`** · `pi-host/src/gateway/usage.ts:66-83` · function · ×0 files · ×0 uses

```ts
export function mapMistralUsage(payload: unknown): UsageLimit[]
```

Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the
top-level percentage is the month fallback), the pay-as-you-go API budget is one `api` window. The two are
independent allowances: requests with `call_source: "vibe_code"` draw on Vibe only, so the Vibe windows lead.
