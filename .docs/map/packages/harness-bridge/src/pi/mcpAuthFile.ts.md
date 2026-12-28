# `packages/harness-bridge/src/pi/mcpAuthFile.ts`

Reads and writes the file of MCP logins that is shared with every Pi of the user's agent dir.

Consumes:
- Pi's own access to the file (`McpOAuthCredentialStore`, which Pi does not export), followed by hand: same keys, same lock per read and write, same lock per renewal

Provides:
- Loading, saving and removing one login and its renewal lock
- An unreadable or damaged file, and a lock held elsewhere, as `EngineError` `unavailable`

Invariants:
- Whatever replaces or removes a login holds its renewal lock, else a renewal under way writes the old login back
- A parse error would quote the file, so it never leaves this module
- The action under the file lock is synchronous: Pi gives up on that lock after 200 ms

Facts:
- `connectorKinds.ts` relies on the `EngineError`: only one leaves a single connector out, any other error fails the whole call
- Older Pi versions kept a login by its URL alone; those entries are left, the Pi that first loads them decides whose they are
- The file is written in place, since it may be a symlink

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/connectorLogins.ts`](connectorLogins.ts.md)
- [`packages/harness-bridge/src/pi/connectorSignIn.ts`](connectorSignIn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`McpAuthFile`](#interface-McpAuthFile) | class | ×1 | ×1 |  | `packages/harness-bridge/src/pi/mcpAuthFile.ts:46-127` |
| [`loginAddress`](#interface-loginAddress) | function | ×1 | ×2 | The `serverUrl` of a stored login. | `packages/harness-bridge/src/pi/mcpAuthFile.ts:40-44` |
| [`loginKey`](#interface-loginKey) | function | ×1 | ×5 | Pi's key of an http server's login. A stdio server, which has none in Pi, goes by a hash of its connection. | `packages/harness-bridge/src/pi/mcpAuthFile.ts:34-37` |
| [`LoginTarget`](#interface-LoginTarget) | type | ×0 | ×0 | Where a login belongs: the part of a connector's connection that an `McpServer` has too. | `packages/harness-bridge/src/pi/mcpAuthFile.ts:22` |

<a id="interface-McpAuthFile"></a>

**`McpAuthFile`** · `packages/harness-bridge/src/pi/mcpAuthFile.ts:46-127` · class · ×1 files · ×1 uses

```ts
export class McpAuthFile
```

<a id="interface-loginAddress"></a>

**`loginAddress`** · `packages/harness-bridge/src/pi/mcpAuthFile.ts:40-44` · function · ×1 files · ×2 uses

```ts
export function loginAddress(target: LoginTarget | ConnectorConnection): string
```

The `serverUrl` of a stored login.

<a id="interface-loginKey"></a>

**`loginKey`** · `packages/harness-bridge/src/pi/mcpAuthFile.ts:34-37` · function · ×1 files · ×5 uses

```ts
export async function loginKey(name: string, target: LoginTarget | ConnectorConnection): Promise<string>
```

Pi's key of an http server's login. A stdio server, which has none in Pi, goes by a hash of its connection.

<a id="interface-LoginTarget"></a>

**`LoginTarget`** · `packages/harness-bridge/src/pi/mcpAuthFile.ts:22` · type · ×0 files · ×0 uses

```ts
export type LoginTarget
```

Where a login belongs: the part of a connector's connection that an `McpServer` has too.
