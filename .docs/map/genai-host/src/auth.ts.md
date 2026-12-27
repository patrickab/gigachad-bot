# `genai-host/src/auth.ts`

Access control of genai-host: creates its two bearer tokens and checks every request to its main port against them.

genai-host listens only on the local machine unless GENAI_HOST_BIND_HOST names another address, but other local processes and web pages could still reach it. The full token opens everything on that port; the gateway token opens only the model gateway and is the only one that sandboxed agents and containers get.

Consumes:
- Token files in gigachad's state directory, or the paths GENAI_HOST_TOKEN_FILE and PI_GATEWAY_TOKEN_FILE name

Provides:
- Tokens created on first start and shared through owner-only files
- A verdict per request: 403 for a browser origin, 401 without a fitting token
- The location of gigachad's state directory for other genai-host modules

Invariants:
- The gateway token opens paths under /v1/ only
- A token file is created exclusively and owner-only, so two processes starting at once agree on one token
- Tokens are compared in constant time

State:
- The two token files in the state directory

Facts:
- Any request with an Origin header is refused, even with a valid token
- An empty token file is waited on for about a second, since another process may be writing it, then reported as an error; deleting it makes a new token
- deploy/lib.sh creates the gateway token file in the same way when it is missing, so both must keep the same path and format

## Directory

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/engine/index.ts`](engine/index.ts.md)
- [`genai-host/src/engine/threadsStore.ts`](engine/threadsStore.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](gateway/completionBridge.ts.md)
- [`genai-host/src/server.ts`](server.ts.md)
- [`genai-host/src/tools/process.ts`](tools/process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadToken`](#interface-loadToken) | function | ×3 | ×4 | Read the shared token, creating it on first start: exclusively and 0600 from the first byte, so two first starts agree… | `genai-host/src/auth.ts:27-42` |
| [`gatewayTokenPath`](#interface-gatewayTokenPath) | constant | ×2 | ×2 |  | `genai-host/src/auth.ts:15` |
| [`stateDir`](#interface-stateDir) | constant | ×2 | ×2 | An empty `XDG_STATE_HOME` counts as unset, as in `state_dir()` of `src/config.py`: both sides must find the same token… | `genai-host/src/auth.ts:13` |
| [`Tokens`](#interface-Tokens) | type | ×1 | ×1 |  | `genai-host/src/auth.ts:17` |
| [`authorize`](#interface-authorize) | function | ×1 | ×1 | Reject browser-originated requests and requests without a token valid for `pathname` (the gateway token: `/v1/*` only). | `genai-host/src/auth.ts:54-61` |
| [`tokenPath`](#interface-tokenPath) | constant | ×0 | ×0 |  | `genai-host/src/auth.ts:14` |

<a id="interface-loadToken"></a>

**`loadToken`** · `genai-host/src/auth.ts:27-42` · function · ×3 files · ×4 uses

```ts
export async function loadToken(path = tokenPath): Promise<string>
```

Read the shared token, creating it on first start: exclusively and 0600 from the first byte, so two first starts
agree on one token and no other user can read it in between.

<a id="interface-gatewayTokenPath"></a>

**`gatewayTokenPath`** · `genai-host/src/auth.ts:15` · constant · ×2 files · ×2 uses

```ts
export const gatewayTokenPath
```

<a id="interface-stateDir"></a>

**`stateDir`** · `genai-host/src/auth.ts:13` · constant · ×2 files · ×2 uses

```ts
export const stateDir
```

An empty `XDG_STATE_HOME` counts as unset, as in `state_dir()` of `src/config.py`: both sides must find the same token files.

<a id="interface-Tokens"></a>

**`Tokens`** · `genai-host/src/auth.ts:17` · type · ×1 files · ×1 uses

```ts
export type Tokens
```

<a id="interface-authorize"></a>

**`authorize`** · `genai-host/src/auth.ts:54-61` · function · ×1 files · ×1 uses

```ts
export function authorize(request: Request, pathname: string, tokens: Tokens): Response | undefined
```

Reject browser-originated requests and requests without a token valid for `pathname` (the gateway token: `/v1/*` only).

<a id="interface-tokenPath"></a>

**`tokenPath`** · `genai-host/src/auth.ts:14` · constant · ×0 files · ×0 uses

```ts
export const tokenPath
```
