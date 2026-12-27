# `packages/harness-bridge/src/connectors/connectorKinds.ts`

Gives an agent the MCP servers of the connectors it names, and offers their logins to the sign-in flow.

A connector is an MCP server defined once and named by agents. This code decides per connector whether the agent gets it or an issue saying why not, and lists and changes the logins behind the harness's login store.

Consumes:
- Connector sources, asked in order; the first that has a name wins
- The harness's store of connector logins
- A question to the server itself whether a browser connector needs a login at all

Provides:
- The agent layer kind `connectors` and the login kind `connector`, sharing what was learned about servers that need no login
- A missing, signed-out, expired or unreadable connector withholds that connector alone and yields an issue

Invariants:
- Two names that differ only in `-` and `_` are one connector
- A connector reaches a thread only when it needs no sign-in, is signed in, or its server said it needs none

State:
- Answers about servers that need no login live in memory for the life of the created kinds

Facts:
- The server is asked only for an HTTP connector with browser sign-in and no stored login; a caller waits at most 2 s, and a later answer counts for the next one
- A failed question is not logged, reads as `login needed` and is asked again after 60 s
- Any error of reading a login is logged and reads as `unreadable`, not only an `EngineError`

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
