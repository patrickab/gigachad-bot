# `packages/harness-bridge/src/pi/mcpAuthFile.ts`

Pi's store of MCP logins, `mcp-auth.json` in the user's agent dir, shared with every Pi of that dir.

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
