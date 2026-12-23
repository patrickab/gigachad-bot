# `pi-host/src/auth.ts`

Loads pi-host's two bearer tokens and checks Origin and token on every request.

The full token opens every route; the gateway token opens only /v1/*. Also exports the state directory that other modules use for their files.

Consumes:
- PI_HOST_TOKEN_FILE, PI_GATEWAY_TOKEN_FILE, XDG_STATE_HOME

Provides:
- loadToken, authorize, Tokens, stateDir, tokenPath, gatewayTokenPath

Facts:
- stateDir is imported by engine/index.ts and tools/process.ts as well as the session runtime (supervisor/config.ts, host/local), so it stays when sessions go

## Directory

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/engine/threadsStore.ts`](engine/threadsStore.ts.md)
- [`pi-host/src/server.ts`](server.ts.md)
- [`pi-host/src/tools/process.ts`](tools/process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stateDir`](#interface-stateDir) | constant | ×2 | ×2 |  | `pi-host/src/auth.ts:12` |
| [`Tokens`](#interface-Tokens) | type | ×1 | ×1 |  | `pi-host/src/auth.ts:16` |
| [`authorize`](#interface-authorize) | function | ×1 | ×1 | Reject browser-originated requests and requests without a token valid for `pathname` (the gateway token: `/v1/*` only). | `pi-host/src/auth.ts:53-60` |
| [`gatewayTokenPath`](#interface-gatewayTokenPath) | constant | ×1 | ×1 |  | `pi-host/src/auth.ts:14` |
| [`loadToken`](#interface-loadToken) | function | ×1 | ×2 | Read the shared token, creating it on first start: exclusively and 0600 from the first byte, so two first starts agree… | `pi-host/src/auth.ts:26-41` |
| [`tokenPath`](#interface-tokenPath) | constant | ×0 | ×0 |  | `pi-host/src/auth.ts:13` |

<a id="interface-stateDir"></a>

**`stateDir`** · `pi-host/src/auth.ts:12` · constant · ×2 files · ×2 uses

```ts
export const stateDir
```

<a id="interface-Tokens"></a>

**`Tokens`** · `pi-host/src/auth.ts:16` · type · ×1 files · ×1 uses

```ts
export type Tokens
```

<a id="interface-authorize"></a>

**`authorize`** · `pi-host/src/auth.ts:53-60` · function · ×1 files · ×1 uses

```ts
export function authorize(request: Request, pathname: string, tokens: Tokens): Response | undefined
```

Reject browser-originated requests and requests without a token valid for `pathname` (the gateway token: `/v1/*` only).

<a id="interface-gatewayTokenPath"></a>

**`gatewayTokenPath`** · `pi-host/src/auth.ts:14` · constant · ×1 files · ×1 uses

```ts
export const gatewayTokenPath
```

<a id="interface-loadToken"></a>

**`loadToken`** · `pi-host/src/auth.ts:26-41` · function · ×1 files · ×2 uses

```ts
export async function loadToken(path = tokenPath): Promise<string>
```

Read the shared token, creating it on first start: exclusively and 0600 from the first byte, so two first starts
agree on one token and no other user can read it in between.

<a id="interface-tokenPath"></a>

**`tokenPath`** · `pi-host/src/auth.ts:13` · constant · ×0 files · ×0 uses

```ts
export const tokenPath
```
