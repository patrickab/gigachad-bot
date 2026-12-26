# `packages/harness-bridge/src/pi/connectorLogins.ts`

The connector logins of Pi (contract `wave-agent-library-specification-237`): `ConnectorLogins` for the program that…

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
