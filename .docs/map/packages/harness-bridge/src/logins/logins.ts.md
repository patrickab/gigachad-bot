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
| [`Login`](#interface-Login) | type | ×1 | ×3 |  | `packages/harness-bridge/src/logins/logins.ts:20-31` |
| [`LoginId`](#interface-LoginId) | type | ×1 | ×1 | `&lt;kind>:&lt;name>`, e.g. `provider:anthropic`, `connector:notion`. Built only by `loginId`. | `packages/harness-bridge/src/logins/logins.ts:7` |
| [`LoginKind`](#interface-LoginKind) | type | ×1 | ×2 |  | `packages/harness-bridge/src/logins/logins.ts:33-44` |
| [`SignInInteraction`](#interface-SignInInteraction) | type | ×1 | ×1 |  | `packages/harness-bridge/src/logins/logins.ts:46-54` |
| [`SignInRefused`](#interface-SignInRefused) | class | ×1 | ×1 | Why a sign-in ended without a login. The message is shown to the owner as it is and quotes neither an answer nor the… | `packages/harness-bridge/src/logins/logins.ts:68` |
| [`loginId`](#interface-loginId) | function | ×1 | ×1 |  | `packages/harness-bridge/src/logins/logins.ts:11-15` |
| [`LoginMethod`](#interface-LoginMethod) | type | ×0 | ×0 | `browser`: a page to approve on. `device_code`: a code typed on another device. | `packages/harness-bridge/src/logins/logins.ts:18` |
| [`SignInInfo`](#interface-SignInInfo) | type | ×0 | ×0 | `page` is opened by the owner, on any machine. | `packages/harness-bridge/src/logins/logins.ts:62-65` |
| [`SignInQuestion`](#interface-SignInQuestion) | type | ×0 | ×0 | `secret` is masked; `pasted_address` is a code, or the address the browser ended on. | `packages/harness-bridge/src/logins/logins.ts:57-59` |

<a id="interface-Login"></a>

**`Login`** · `packages/harness-bridge/src/logins/logins.ts:20-31` · type · ×1 files · ×3 uses

```ts
export type Login
```

<a id="interface-LoginId"></a>

**`LoginId`** · `packages/harness-bridge/src/logins/logins.ts:7` · type · ×1 files · ×1 uses

```ts
export type LoginId
```

`<kind>:<name>`, e.g. `provider:anthropic`, `connector:notion`. Built only by `loginId`.

<a id="interface-LoginKind"></a>

**`LoginKind`** · `packages/harness-bridge/src/logins/logins.ts:33-44` · type · ×1 files · ×2 uses

```ts
export type LoginKind
```

<a id="interface-SignInInteraction"></a>

**`SignInInteraction`** · `packages/harness-bridge/src/logins/logins.ts:46-54` · type · ×1 files · ×1 uses

```ts
export type SignInInteraction
```

<a id="interface-SignInRefused"></a>

**`SignInRefused`** · `packages/harness-bridge/src/logins/logins.ts:68` · class · ×1 files · ×1 uses

```ts
export class SignInRefused extends Error
```

Why a sign-in ended without a login. The message is shown to the owner as it is and quotes neither an answer nor the service's raw reply.

<a id="interface-loginId"></a>

**`loginId`** · `packages/harness-bridge/src/logins/logins.ts:11-15` · function · ×1 files · ×1 uses

```ts
export function loginId(kind: string, name: string): LoginId
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `packages/harness-bridge/src/logins/logins.ts:18` · type · ×0 files · ×0 uses

```ts
export type LoginMethod
```

`browser`: a page to approve on. `device_code`: a code typed on another device.

<a id="interface-SignInInfo"></a>

**`SignInInfo`** · `packages/harness-bridge/src/logins/logins.ts:62-65` · type · ×0 files · ×0 uses

```ts
export type SignInInfo
```

`page` is opened by the owner, on any machine.

<a id="interface-SignInQuestion"></a>

**`SignInQuestion`** · `packages/harness-bridge/src/logins/logins.ts:57-59` · type · ×0 files · ×0 uses

```ts
export type SignInQuestion
```

`secret` is masked; `pasted_address` is a code, or the address the browser ended on.
