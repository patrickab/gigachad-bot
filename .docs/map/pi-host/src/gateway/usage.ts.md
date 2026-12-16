# `pi-host/src/gateway/usage.ts`

`GET /usage`: the Anthropic subscription quota, cached process-wide for 60 s.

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
| [`FetchJson`](#interface-FetchJson) | type | ×1 | ×1 |  | `pi-host/src/gateway/usage.ts:19` |
| [`createUsage`](#interface-createUsage) | function | ×1 | ×1 | A `/usage` handler with one cache; failures are cached too, so a 429ing endpoint is not hammered. | `pi-host/src/gateway/usage.ts:59-82` |
| [`UsageLimit`](#interface-UsageLimit) | type | ×0 | ×0 |  | `pi-host/src/gateway/usage.ts:17` |
| [`UsageReport`](#interface-UsageReport) | type | ×0 | ×0 |  | `pi-host/src/gateway/usage.ts:18` |
| [`mapAnthropicUsage`](#interface-mapAnthropicUsage) | function | ×0 | ×0 | Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label). | `pi-host/src/gateway/usage.ts:32-49` |

<a id="interface-FetchJson"></a>

**`FetchJson`** · `pi-host/src/gateway/usage.ts:19` · type · ×1 files · ×1 uses

```ts
export type FetchJson
```

<a id="interface-createUsage"></a>

**`createUsage`** · `pi-host/src/gateway/usage.ts:59-82` · function · ×1 files · ×1 uses

```ts
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson)
```

A `/usage` handler with one cache; failures are cached too, so a 429ing endpoint is not hammered.

<a id="interface-UsageLimit"></a>

**`UsageLimit`** · `pi-host/src/gateway/usage.ts:17` · type · ×0 files · ×0 uses

```ts
export type UsageLimit
```

<a id="interface-UsageReport"></a>

**`UsageReport`** · `pi-host/src/gateway/usage.ts:18` · type · ×0 files · ×0 uses

```ts
export type UsageReport
```

<a id="interface-mapAnthropicUsage"></a>

**`mapAnthropicUsage`** · `pi-host/src/gateway/usage.ts:32-49` · function · ×0 files · ×0 uses

```ts
export function mapAnthropicUsage(payload: unknown): UsageLimit[]
```

Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label).
