# `packages/harness-bridge/src/logins/logins.ts`

The types by which one sign-in flow reaches everything that needs a login.

Provides:
- What a login kind implements and what a sign-in flow offers it

Invariants:
- No `Login`, `SignInInfo` or `SignInRefused` message holds an answer, a key or a token, nor a service's raw reply
- Listing uses no network and starts no sign-in

Facts:
- A question's `signal` withdraws only that question, so that a pasted address and a browser callback can be awaited at once

## Directory

- [`packages/harness-bridge/src/logins/`](../logins.md)

## Imported by

- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](../connectors/connectorKinds.ts.md)
- [`packages/harness-bridge/src/connectors/connectorLogins.ts`](../connectors/connectorLogins.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Login`](#interface-Login) | type | ×1 | ×3 |  | `packages/harness-bridge/src/logins/logins.ts:18-29` |
| [`LoginId`](#interface-LoginId) | type | ×1 | ×1 | `&lt;kind>:&lt;name>`, e.g. `provider:anthropic`, `connector:notion`. | `packages/harness-bridge/src/logins/logins.ts:5` |
| [`LoginKind`](#interface-LoginKind) | type | ×1 | ×2 |  | `packages/harness-bridge/src/logins/logins.ts:31-42` |
| [`SignInInteraction`](#interface-SignInInteraction) | type | ×1 | ×1 |  | `packages/harness-bridge/src/logins/logins.ts:44-49` |
| [`SignInRefused`](#interface-SignInRefused) | class | ×1 | ×1 | Its message is shown to the owner as it is, so it quotes neither an answer nor the service's raw reply. | `packages/harness-bridge/src/logins/logins.ts:62` |
| [`loginId`](#interface-loginId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/logins/logins.ts:9-13` |
| [`LoginMethod`](#interface-LoginMethod) | type | ×0 | ×0 | `browser`: a page to approve on. `device_code`: a code typed on another device. | `packages/harness-bridge/src/logins/logins.ts:16` |
| [`SignInInfo`](#interface-SignInInfo) | type | ×0 | ×0 |  | `packages/harness-bridge/src/logins/logins.ts:56-59` |
| [`SignInQuestion`](#interface-SignInQuestion) | type | ×0 | ×0 | `pasted_address`: a code, or the address the browser ended on. | `packages/harness-bridge/src/logins/logins.ts:52-54` |

<a id="interface-Login"></a>

**`Login`** · `packages/harness-bridge/src/logins/logins.ts:18-29` · type · ×1 files · ×3 uses

```ts
export type Login
```

<a id="interface-LoginId"></a>

**`LoginId`** · `packages/harness-bridge/src/logins/logins.ts:5` · type · ×1 files · ×1 uses

```ts
export type LoginId
```

`<kind>:<name>`, e.g. `provider:anthropic`, `connector:notion`.

<a id="interface-LoginKind"></a>

**`LoginKind`** · `packages/harness-bridge/src/logins/logins.ts:31-42` · type · ×1 files · ×2 uses

```ts
export type LoginKind
```

<a id="interface-SignInInteraction"></a>

**`SignInInteraction`** · `packages/harness-bridge/src/logins/logins.ts:44-49` · type · ×1 files · ×1 uses

```ts
export type SignInInteraction
```

<a id="interface-SignInRefused"></a>

**`SignInRefused`** · `packages/harness-bridge/src/logins/logins.ts:62` · class · ×1 files · ×1 uses

```ts
export class SignInRefused extends Error
```

Its message is shown to the owner as it is, so it quotes neither an answer nor the service's raw reply.

<a id="interface-loginId"></a>

**`loginId`** · `packages/harness-bridge/src/logins/logins.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function loginId(kind: string, name: string): LoginId
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `packages/harness-bridge/src/logins/logins.ts:16` · type · ×0 files · ×0 uses

```ts
export type LoginMethod
```

`browser`: a page to approve on. `device_code`: a code typed on another device.

<a id="interface-SignInInfo"></a>

**`SignInInfo`** · `packages/harness-bridge/src/logins/logins.ts:56-59` · type · ×0 files · ×0 uses

```ts
export type SignInInfo
```

<a id="interface-SignInQuestion"></a>

**`SignInQuestion`** · `packages/harness-bridge/src/logins/logins.ts:52-54` · type · ×0 files · ×0 uses

```ts
export type SignInQuestion
```

`pasted_address`: a code, or the address the browser ended on.
