# `packages/harness-bridge/src/roles/runRole.ts`

Starts an agent session from a role, sends its task and answers the first turn's result later.

This is how a consumer runs a role on any engine without assembling the session itself. It merges the role with the run's model settings, gives the session access to the tool servers the role names and sends the task as the first message.

Consumes:
- A loaded role and an engine
- The grants of the consumer's running tool servers, matched by the names the role uses

Provides:
- The new session at once, and a promise for the first turn's result as `Engine.awaitTurn` answers it
- A last change of the resolved definition, tool server grants included, by the run's `adaptAgent` right before the session is created

Invariants:
- Harness and tool servers are checked before the session is created, so a refused run leaves none behind
- The task travels only in the first message, not in the agent definition, which keeps the prompt prefix cacheable
- Tool grants are bound to the session before the first message is sent
- Every grant is revoked when creating the session, a bind or the first send fails, and the caller gets that failure unchanged
- The run's own harness, model and thinking win over the role's defaults

Facts:
- No global, project or agent settings apply, and Pi extension paths and files to copy are not completed: the extras go to the engine as the role writes them
- A failed bind or first send leaves the created session behind; only its grants are revoked
- A missing or invalid structured output of the first turn is not asked for again
- The result promise is marked handled at creation, so awaiting it late raises no unhandled rejection
- A throwing `adaptAgent` revokes the grants like a failed session creation
- A failing revoke is only logged: it shares its cause with a failing bind (the token state file) and must not hide the first error

## Directory

- [`packages/harness-bridge/src/roles/`](../roles.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](../places/layer.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](role.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runRole`](#interface-runRole) | function | ×0 | ×0 | Starts a session of `role` and sends it the task as its first message. A harness or tool server that does not fit… | `packages/harness-bridge/src/roles/runRole.ts:17-53` |

<a id="interface-runRole"></a>

**`runRole`** · `packages/harness-bridge/src/roles/runRole.ts:17-53` · function · ×0 files · ×0 uses

```ts
export async function runRole(engine: Engine, role: Role, run: RoleRunInput): Promise<RoleRun>
```

Starts a session of `role` and sends it the task as its first message. A harness or tool server that does not fit
rejects before a session exists.
