# `packages/harness-bridge/src/connectors/connectorKinds.ts`

What connectors add to agents and to the sign-in flow (contracts `connectors`, `wave-agent-library-specification-237`):…

## Directory

- [`packages/harness-bridge/src/connectors/`](../connectors.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](connector.ts.md)
- [`packages/harness-bridge/src/connectors/connectorLogins.ts`](connectorLogins.ts.md)
- [`packages/harness-bridge/src/connectors/serverSignIn.ts`](serverSignIn.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/logins/logins.ts`](../logins/logins.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`connectorKinds`](#interface-connectorKinds) | function | ×0 | ×0 | Both kinds of one call share what they learned about servers that need no login. | `packages/harness-bridge/src/connectors/connectorKinds.ts:32-105` |

<a id="interface-connectorKinds"></a>

**`connectorKinds`** · `packages/harness-bridge/src/connectors/connectorKinds.ts:32-105` · function · ×0 files · ×0 uses

```ts
export function connectorKinds(options: { sources: readonly ConnectorSource[]; logins: ConnectorLogins }): {
  layerKind: LayerKind;
  loginKind: LoginKind;
}
```

Both kinds of one call share what they learned about servers that need no login.
