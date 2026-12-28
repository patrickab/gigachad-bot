# `packages/harness-bridge/src/pi/connectorLogins.ts`

Keeps the sign-ins to MCP servers in the login file shared with Pi and sends requests with them.

Consumes:
- Pi's `mcp-auth.json` through `mcpAuthFile.ts`, and Pi's MCP package for renewal, loaded on first use
- `connectorSignIn.ts` to obtain a new login from the owner

Provides:
- Sign-in state, sign-in and sign-out per connector for the embedding program
- Requests to an http server and environment variables for a stdio server with the stored login

Invariants:
- Pi's MCP package is never loaded at import: every engine client loads this module
- Saving or removing a login holds its renewal lock

Facts:
- Nothing is cached: a login changed elsewhere, as by a Pi in a terminal, counts at once
- `expired` is an entry without a usable access token; a Pi in a terminal leaves such an entry also when its first sign-in was given up
- A renewal failing for a passing reason changes nothing; a final OAuth code is final whatever its status, and so is a 4xx of the token endpoint without a code, which Pi alone would take as passing
- Only the listed passing codes are retried, every other code is final, since services have their own for a dead refresh token (GitHub `bad_refresh_token`)
- A refused login is expired only when the stored one is still the token that was sent

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/connectorSignIn.ts`](connectorSignIn.ts.md)
- [`packages/harness-bridge/src/pi/mcpAuthFile.ts`](mcpAuthFile.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/pi/service/connectorRelay.ts`](service/connectorRelay.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piConnectorLogins`](#interface-piConnectorLogins) | function | ×2 | ×2 | `agentDir`: the user's Pi agent dir, default `piAgentDir()`. | `packages/harness-bridge/src/pi/connectorLogins.ts:73-171` |
| [`ConnectorCredentials`](#interface-ConnectorCredentials) | type | ×1 | ×1 | Uses the logins of the harness for a server with `signIn`. Internal to src/pi. | `packages/harness-bridge/src/pi/connectorLogins.ts:28-37` |

<a id="interface-piConnectorLogins"></a>

**`piConnectorLogins`** · `packages/harness-bridge/src/pi/connectorLogins.ts:73-171` · function · ×2 files · ×2 uses

```ts
export function piConnectorLogins({ agentDir = piAgentDir() }: { agentDir?: string } = {}): ConnectorLogins & ConnectorCredentials
```

`agentDir`: the user's Pi agent dir, default `piAgentDir()`.

<a id="interface-ConnectorCredentials"></a>

**`ConnectorCredentials`** · `packages/harness-bridge/src/pi/connectorLogins.ts:28-37` · type · ×1 files · ×1 uses

```ts
export type ConnectorCredentials
```

Uses the logins of the harness for a server with `signIn`. Internal to src/pi.
