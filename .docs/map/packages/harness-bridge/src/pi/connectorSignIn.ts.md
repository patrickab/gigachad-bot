# `packages/harness-bridge/src/pi/connectorSignIn.ts`

Obtains a new login for an MCP server from the owner, by a key or in the browser.

Consumes:
- Pi's MCP sign-in, loaded with the first sign-in

Provides:
- The login to store, or a refusal in a fixed sentence

Invariants:
- Errors of Pi's sign-in can quote the pasted address or the service's reply: they only choose a sentence and are never passed on, set as `cause` or logged

Facts:
- The browser sign-in runs on an empty state in memory: on the stored one Pi drops the old client and its tokens before the new login exists
- The browser may run on another machine, so the local callback and the pasted address are awaited at once
- A request without an answer must reject as `TypeError`, because Pi's discovery goes on after any other error

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/mcpAuthFile.ts`](mcpAuthFile.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/connectorLogins.ts`](connectorLogins.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PI_CLIENT`](#interface-PI_CLIENT) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/connectorSignIn.ts:19` |
| [`Unreachable`](#interface-Unreachable) | class | ×1 | ×1 | A `TypeError`, because Pi's discovery goes on after any other error. | `packages/harness-bridge/src/pi/connectorSignIn.ts:23` |
| [`fetchOrUnreachable`](#interface-fetchOrUnreachable) | function | ×1 | ×1 | `fetch` that rejects `Unreachable`, which Pi takes as "no network", when no answer comes. | `packages/harness-bridge/src/pi/connectorSignIn.ts:163-169` |
| [`signInWithBrowser`](#interface-signInWithBrowser) | function | ×1 | ×1 | Rejects with `SignInRefused`, or with the signal's abort. | `packages/harness-bridge/src/pi/connectorSignIn.ts:53-65` |
| [`signInWithKey`](#interface-signInWithKey) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/connectorSignIn.ts:43-50` |

<a id="interface-PI_CLIENT"></a>

**`PI_CLIENT`** · `packages/harness-bridge/src/pi/connectorSignIn.ts:19` · constant · ×1 files · ×1 uses

```ts
export const PI_CLIENT
```

<a id="interface-Unreachable"></a>

**`Unreachable`** · `packages/harness-bridge/src/pi/connectorSignIn.ts:23` · class · ×1 files · ×1 uses

```ts
export class Unreachable extends TypeError
```

A `TypeError`, because Pi's discovery goes on after any other error.

<a id="interface-fetchOrUnreachable"></a>

**`fetchOrUnreachable`** · `packages/harness-bridge/src/pi/connectorSignIn.ts:163-169` · function · ×1 files · ×1 uses

```ts
export async function fetchOrUnreachable(input: string | URL, init?: RequestInit): Promise<Response>
```

`fetch` that rejects `Unreachable`, which Pi takes as "no network", when no answer comes.

<a id="interface-signInWithBrowser"></a>

**`signInWithBrowser`** · `packages/harness-bridge/src/pi/connectorSignIn.ts:53-65` · function · ×1 files · ×1 uses

```ts
export async function signInWithBrowser(
  connector: Connector,
  serverUrl: string,
  signIn: BrowserSignIn,
  interaction: SignInInteraction,
): Promise<McpOAuthState>
```

Rejects with `SignInRefused`, or with the signal's abort.

<a id="interface-signInWithKey"></a>

**`signInWithKey`** · `packages/harness-bridge/src/pi/connectorSignIn.ts:43-50` · function · ×1 files · ×1 uses

```ts
export async function signInWithKey(connector: Connector, interaction: SignInInteraction): Promise<McpOAuthState>
```
