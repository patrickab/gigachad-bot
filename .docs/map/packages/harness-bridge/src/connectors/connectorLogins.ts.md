# `packages/harness-bridge/src/connectors/connectorLogins.ts`

What a harness must offer to keep the logins of connectors.

Consumes:
- The connector definition and the sign-in interaction of `logins/`

Provides:
- The contract of a login store, implemented by the harness adapter

Invariants:
- One login per connector name and connection
- A stored login is replaced only once the new one is complete

Facts:
- Reading a login's state uses no network; `expired` means it cannot be renewed without the owner

## Directory

- [`packages/harness-bridge/src/connectors/`](../connectors.md)

## Imports

- [`packages/harness-bridge/src/connectors/connector.ts`](connector.ts.md)
- [`packages/harness-bridge/src/logins/logins.ts`](../logins/logins.ts.md)

## Imported by

- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](connectorKinds.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectorLogins`](#interface-ConnectorLogins) | type | ×1 | ×1 | Where a harness keeps the logins of connectors; one per connector name and connection. | `packages/harness-bridge/src/connectors/connectorLogins.ts:9-16` |

<a id="interface-ConnectorLogins"></a>

**`ConnectorLogins`** · `packages/harness-bridge/src/connectors/connectorLogins.ts:9-16` · type · ×1 files · ×1 uses

```ts
export type ConnectorLogins
```

Where a harness keeps the logins of connectors; one per connector name and connection.
