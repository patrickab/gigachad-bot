# `packages/harness-bridge/src/tools/tokenStore.ts`

Keeps the access tokens of the tool server and says which session, role and tools each one stands for.

Every agent thread reaches the tool server with its own token, issued for it and then bound to its session. Clients started elsewhere use fixed tokens from the consumer's configuration. Bound tokens are kept on disk so running threads survive a restart of the consumer.

Consumes:
- An optional JSON state file with the bound tokens
- The fixed tokens of the consumer's configuration

Provides:
- The grant behind a token, or nothing for an unknown, unbound or revoked one
- The token last bound to a session, also after a restart
- The tokens a session's revocation dropped, so the server can end their waiting calls

Invariants:
- An issued token resolves to nothing until it is bound to a session
- Tokens are kept in the order they were last bound, in memory and in the file: the latest grant of a session is read from that order
- State file writes run one after another and replace the file by rename, so it holds the state of the last write that succeeded
- The state file is readable only by its owner (mode 0600), since it holds live tokens

State:
- Issued tokens in memory; only bound ones are written to the state file
- Fixed tokens in memory only, bound to no session

Facts:
- A missing state file is an empty state; an unreadable or malformed one makes opening fail
- A failed write rejects the bind or revoke that caused it but does not block later writes

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/mcp.ts`](mcp.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ResolvedToken`](#interface-ResolvedToken) | type | ×2 | ×4 |  | `packages/harness-bridge/src/tools/tokenStore.ts:13` |
| [`TokenStore`](#interface-TokenStore) | class | ×1 | ×1 |  | `packages/harness-bridge/src/tools/tokenStore.ts:18-103` |
| [`Grant`](#interface-Grant) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/tokenStore.ts:12` |
| [`StoredToken`](#interface-StoredToken) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/tokenStore.ts:16` |

<a id="interface-ResolvedToken"></a>

**`ResolvedToken`** · `packages/harness-bridge/src/tools/tokenStore.ts:13` · type · ×2 files · ×4 uses

```ts
export type ResolvedToken
```

<a id="interface-TokenStore"></a>

**`TokenStore`** · `packages/harness-bridge/src/tools/tokenStore.ts:18-103` · class · ×1 files · ×1 uses

```ts
export class TokenStore
```

<a id="interface-Grant"></a>

**`Grant`** · `packages/harness-bridge/src/tools/tokenStore.ts:12` · type · ×0 files · ×0 uses

```ts
export type Grant
```

<a id="interface-StoredToken"></a>

**`StoredToken`** · `packages/harness-bridge/src/tools/tokenStore.ts:16` · type · ×0 files · ×0 uses

```ts
export type StoredToken
```
