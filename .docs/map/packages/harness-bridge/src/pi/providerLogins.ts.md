# `packages/harness-bridge/src/pi/providerLogins.ts`

Signs the owner in to Pi's model providers, and to a further Claude subscription whose login goes to the caller.

Consumes:
- Pi's `ModelRuntime` over the agent dir's `auth.json` and `models.json`, loaded on first use

Provides:
- The login kinds `provider` and `claude`

Invariants:
- Pi's SDK is never loaded at import: every engine client loads this module
- Pi's error texts can quote the pasted code or a token endpoint's reply: they only choose a sentence and are never passed on, set as `cause` or logged

Facts:
- A runtime is built per call, so a login made in a terminal Pi shows at the next `list`
- The `claude` sign-in runs over a credential store in memory, so `auth.json` is neither read nor written
- Which ways a subscription signs in is listed by hand, since Pi tells them only once a sign-in runs
- Providers that only `models.json` defines are left out, for which Pi would make up a sign-in with a key

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`claudeAccountLogin`](#interface-claudeAccountLogin) | function | ×1 | ×0 | Signs in to a further Claude subscription and hands the login to `store`; Pi's own login file stays untouched. | `packages/harness-bridge/src/pi/providerLogins.ts:106-139` |
| [`providerLogins`](#interface-providerLogins) | function | ×1 | ×0 |  | `packages/harness-bridge/src/pi/providerLogins.ts:63-103` |

<a id="interface-claudeAccountLogin"></a>

**`claudeAccountLogin`** · `packages/harness-bridge/src/pi/providerLogins.ts:106-139` · function · ×1 files · ×0 uses

```ts
export function claudeAccountLogin(store: (credential: OAuthCredential) => Promise<void>): LoginKind
```

Signs in to a further Claude subscription and hands the login to `store`; Pi's own login file stays untouched.

<a id="interface-providerLogins"></a>

**`providerLogins`** · `packages/harness-bridge/src/pi/providerLogins.ts:63-103` · function · ×1 files · ×0 uses

```ts
export function providerLogins({ agentDir = piAgentDir() }: { agentDir?: string } = {}): LoginKind
```
