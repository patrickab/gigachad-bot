# `genai-host/src/tools/passkeyAuthenticator.ts`

Signs in or registers with a passkey in a running Chrome: a virtual authenticator exists only while one button of the…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/passkeys.ts`](passkeys.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Passkey`](#interface-Passkey) | type | ×2 | ×3 | A credential as the backend stores it; all but the site is base64. | `genai-host/src/tools/passkeyAuthenticator.ts:6` |
| [`registerPasskey`](#interface-registerPasskey) | function | ×1 | ×1 | Runs `press` on the page at `pageUrl` and answers with the passkey the page registered. | `genai-host/src/tools/passkeyAuthenticator.ts:42-50` |
| [`signInWithPasskey`](#interface-signInWithPasskey) | function | ×1 | ×1 | Runs `press` on the page at `pageUrl` and answers once the page got a signature of `passkey`. | `genai-host/src/tools/passkeyAuthenticator.ts:31-39` |
| [`CEREMONY_TIMEOUT_MS`](#interface-CEREMONY_TIMEOUT_MS) | constant | ×0 | ×0 |  | `genai-host/src/tools/passkeyAuthenticator.ts:17` |

<a id="interface-Passkey"></a>

**`Passkey`** · `genai-host/src/tools/passkeyAuthenticator.ts:6` · type · ×2 files · ×3 uses

```ts
export type Passkey
```

A credential as the backend stores it; all but the site is base64.

<a id="interface-registerPasskey"></a>

**`registerPasskey`** · `genai-host/src/tools/passkeyAuthenticator.ts:42-50` · function · ×1 files · ×1 uses

```ts
export async function registerPasskey(cdpUrl: string, pageUrl: string, press: () => Promise<void>, timeoutMs = CEREMONY_TIMEOUT_MS): Promise<Passkey>
```

Runs `press` on the page at `pageUrl` and answers with the passkey the page registered.

<a id="interface-signInWithPasskey"></a>

**`signInWithPasskey`** · `genai-host/src/tools/passkeyAuthenticator.ts:31-39` · function · ×1 files · ×1 uses

```ts
export async function signInWithPasskey(cdpUrl: string, pageUrl: string, passkey: Passkey, press: () => Promise<void>, timeoutMs = CEREMONY_TIMEOUT_MS): Promise<void>
```

Runs `press` on the page at `pageUrl` and answers once the page got a signature of `passkey`.

<a id="interface-CEREMONY_TIMEOUT_MS"></a>

**`CEREMONY_TIMEOUT_MS`** · `genai-host/src/tools/passkeyAuthenticator.ts:17` · constant · ×0 files · ×0 uses

```ts
export const CEREMONY_TIMEOUT_MS
```
