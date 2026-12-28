# `genai-host/src/auth.ts`

Access control of genai-host: creates its two bearer tokens and checks every request to its main port against them.

Other local processes and web pages could reach genai-host on the loopback address. The full token opens every route of the main port; the gateway token opens only the model gateway and is the one sandboxed processes get.

Consumes:
- Token files in gigachad's state folder, or the paths GENAI_HOST_TOKEN_FILE and PI_GATEWAY_TOKEN_FILE name

Provides:
- Tokens created on first use and shared through owner-only files
- A verdict per request: 403 for a browser origin, 401 without a fitting token
- The location of gigachad's state folder for other genai-host modules

Invariants:
- The gateway token opens paths under /v1/ only
- The token files have two writers, `loadToken` and, for the gateway token, `export_pi_gateway_environment` in deploy/lib.sh: both publish a complete 0600 file by hard link, because readers do not wait and treat an empty file as an error
- The rule for the state folder (an empty XDG_STATE_HOME counts as unset) must match `state_dir()` in src/config.py and in deploy/lib.sh, or the processes look for different token files
- Tokens are compared in constant time

State:
- The two token files in the state folder

Facts:
- Any request with an Origin header is refused, even with a valid token
- An empty token file is an error: deleting it makes a new token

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
| [`loadToken`](#interface-loadToken) | function | ×3 | ×4 | The token in the file at `path`, which is created with a new one when missing. | `genai-host/src/auth.ts:33-42` |
| [`gatewayTokenPath`](#interface-gatewayTokenPath) | constant | ×2 | ×2 |  | `genai-host/src/auth.ts:13` |
| [`stateDir`](#interface-stateDir) | constant | ×2 | ×2 | `\|\|`: an empty XDG_STATE_HOME counts as unset for the backend too, which reads the same token files | `genai-host/src/auth.ts:11` |
| [`Tokens`](#interface-Tokens) | type | ×1 | ×1 |  | `genai-host/src/auth.ts:15` |
| [`authorize`](#interface-authorize) | function | ×1 | ×1 | The refusal to answer `request` with, or undefined when it may pass. | `genai-host/src/auth.ts:53-60` |
| [`tokenPath`](#interface-tokenPath) | constant | ×0 | ×0 |  | `genai-host/src/auth.ts:12` |

<a id="interface-loadToken"></a>

**`loadToken`** · `genai-host/src/auth.ts:33-42` · function · ×3 files · ×4 uses

```ts
export async function loadToken(path = tokenPath): Promise<string>
```

The token in the file at `path`, which is created with a new one when missing.

<a id="interface-gatewayTokenPath"></a>

**`gatewayTokenPath`** · `genai-host/src/auth.ts:13` · constant · ×2 files · ×2 uses

```ts
export const gatewayTokenPath
```

<a id="interface-stateDir"></a>

**`stateDir`** · `genai-host/src/auth.ts:11` · constant · ×2 files · ×2 uses

```ts
export const stateDir
```

`||`: an empty XDG_STATE_HOME counts as unset for the backend too, which reads the same token files

<a id="interface-Tokens"></a>

**`Tokens`** · `genai-host/src/auth.ts:15` · type · ×1 files · ×1 uses

```ts
export type Tokens
```

<a id="interface-authorize"></a>

**`authorize`** · `genai-host/src/auth.ts:53-60` · function · ×1 files · ×1 uses

```ts
export function authorize(request: Request, pathname: string, tokens: Tokens): Response | undefined
```

The refusal to answer `request` with, or undefined when it may pass.

<a id="interface-tokenPath"></a>

**`tokenPath`** · `genai-host/src/auth.ts:12` · constant · ×0 files · ×0 uses

```ts
export const tokenPath
```
