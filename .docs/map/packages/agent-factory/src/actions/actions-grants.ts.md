# `packages/agent-factory/src/actions/actions-grants.ts`

Command-line actions that let a chat thread outside the factory act as its supervisor, by issuing access grants

A thread of another program, such as gigachad, gets the supervisor's tools over MCP from the factory's tool server. The host issues a grant, binds it to the thread once that exists, and revokes it at the end.

Consumes:
- The factory's tool server, which holds grants, tokens and bindings

Provides:
- The server address and headers a host hands to its thread
- Binding of a grant to a session, and revocation of one grant, bound or not, or of all of a session's tokens

Invariants:
- None of these actions has a view, so no agent role is offered them
- A grant is bound at most once, and its token is rejected until then
- Revoking takes exactly one of grant and session

Facts:
- The caller's thread id and the engine's id of the thread can differ: revocation goes by the first, engine calls by the second
- A tool server restart forgets grant ids: a grant bound before it can be revoked by session only
- Issuing starts the tool server when none is listening

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GRANTS`](#interface-GRANTS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-grants.ts:11-65` |

<a id="interface-GRANTS"></a>

**`GRANTS`** · `packages/agent-factory/src/actions/actions-grants.ts:11-65` · constant · ×0 files · ×0 uses

```ts
export const GRANTS
```
