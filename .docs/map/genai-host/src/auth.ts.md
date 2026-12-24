# `genai-host/src/auth.ts`

Bearer tokens and Origin check (M5): loopback is no boundary.

## Directory

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/engine/threadsStore.ts`](engine/threadsStore.ts.md)
- [`genai-host/src/server.ts`](server.ts.md)
- [`genai-host/src/tools/process.ts`](tools/process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stateDir`](#interface-stateDir) | constant | ×2 | ×2 |  | `genai-host/src/auth.ts:12` |
| [`Tokens`](#interface-Tokens) | type | ×1 | ×1 |  | `genai-host/src/auth.ts:16` |
| [`authorize`](#interface-authorize) | function | ×1 | ×1 | Reject browser-originated requests and requests without a token valid for `pathname` (the gateway token: `/v1/*` only). | `genai-host/src/auth.ts:53-60` |
| [`gatewayTokenPath`](#interface-gatewayTokenPath) | constant | ×1 | ×1 |  | `genai-host/src/auth.ts:14` |
| [`loadToken`](#interface-loadToken) | function | ×1 | ×2 | Read the shared token, creating it on first start: exclusively and 0600 from the first byte, so two first starts agree… | `genai-host/src/auth.ts:26-41` |
| [`tokenPath`](#interface-tokenPath) | constant | ×0 | ×0 |  | `genai-host/src/auth.ts:13` |

<a id="interface-stateDir"></a>

**`stateDir`** · `genai-host/src/auth.ts:12` · constant · ×2 files · ×2 uses

```ts
export const stateDir
```

<a id="interface-Tokens"></a>

**`Tokens`** · `genai-host/src/auth.ts:16` · type · ×1 files · ×1 uses

```ts
export type Tokens
```

<a id="interface-authorize"></a>

**`authorize`** · `genai-host/src/auth.ts:53-60` · function · ×1 files · ×1 uses

```ts
export function authorize(request: Request, pathname: string, tokens: Tokens): Response | undefined
```

Reject browser-originated requests and requests without a token valid for `pathname` (the gateway token: `/v1/*` only).

<a id="interface-gatewayTokenPath"></a>

**`gatewayTokenPath`** · `genai-host/src/auth.ts:14` · constant · ×1 files · ×1 uses

```ts
export const gatewayTokenPath
```

<a id="interface-loadToken"></a>

**`loadToken`** · `genai-host/src/auth.ts:26-41` · function · ×1 files · ×2 uses

```ts
export async function loadToken(path = tokenPath): Promise<string>
```

Read the shared token, creating it on first start: exclusively and 0600 from the first byte, so two first starts
agree on one token and no other user can read it in between.

<a id="interface-tokenPath"></a>

**`tokenPath`** · `genai-host/src/auth.ts:13` · constant · ×0 files · ×0 uses

```ts
export const tokenPath
```
