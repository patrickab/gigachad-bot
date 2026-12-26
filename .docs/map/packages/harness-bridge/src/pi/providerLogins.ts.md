# `packages/harness-bridge/src/pi/providerLogins.ts`

The login kinds over Pi's model providers (contracts `sign-in`, `pi-provider-logins`, `claude-account`): `provider`,…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`claudeAccountLogin`](#interface-claudeAccountLogin) | function | ×1 | ×0 | Kind `claude`, one login `account`: signs in to a further Claude subscription and hands the login to `store`. | `packages/harness-bridge/src/pi/providerLogins.ts:112-145` |
| [`providerLogins`](#interface-providerLogins) | function | ×1 | ×0 |  | `packages/harness-bridge/src/pi/providerLogins.ts:70-109` |

<a id="interface-claudeAccountLogin"></a>

**`claudeAccountLogin`** · `packages/harness-bridge/src/pi/providerLogins.ts:112-145` · function · ×1 files · ×0 uses

```ts
export function claudeAccountLogin(store: (credential: OAuthCredential) => Promise<void>): LoginKind
```

Kind `claude`, one login `account`: signs in to a further Claude subscription and hands the login to `store`.

<a id="interface-providerLogins"></a>

**`providerLogins`** · `packages/harness-bridge/src/pi/providerLogins.ts:70-109` · function · ×1 files · ×0 uses

```ts
export function providerLogins({ agentDir = piAgentDir() }: { agentDir?: string } = {}): LoginKind
```
