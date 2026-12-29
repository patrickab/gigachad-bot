# `packages/harness-bridge/src/roles/runRole.ts`

Starts an agent session from a role and sends its task, and asks again for a missing structured result.

This is how a consumer runs a role on any engine. It merges the role with the run's model settings, gives the session access to the tool servers the role names and sends the task as the first message. A second function serves callers that send turns with a required output schema: when the turn's final message does not fit, the agent is asked for it once more, so a slip in the format does not lose the work.

Consumes:
- A loaded role and an engine
- The consumer's running tool servers, matched by the names the role uses

Provides:
- The new session at once, and a promise for the first turn's result as `Engine.awaitTurn` answers it
- The result of any turn sent with an output schema, with a second request when the output is missing or invalid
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
- The output is asked for again only when the turn failed for a reason other than `error`, never after an interrupt
- A harness without the `handoff` capability is not refused: the turn's own failure then stands
- A result got by asking again carries `usage: null`, and the cost of asking goes only to the usage callback, also when asking failed
- The result promise is marked handled at creation, so awaiting it late raises no unhandled rejection
- The output is not validated again here: the engine's result is trusted
- A throwing `adaptAgent` revokes the grants like a failed session creation
- A failing revoke is only logged: it shares its cause with a failing bind (the token state file) and must not hide the first error
- When asking again fails with an engine error other than a missing capability, the failed result's message says so; status and reason stay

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
| [`awaitHandoff`](#interface-awaitHandoff) | function | ×0 | ×0 | The result of a turn sent with `schema` as its output schema. When the output is missing or invalid, the agent is asked… | `packages/harness-bridge/src/roles/runRole.ts:107-126` |
| [`runRole`](#interface-runRole) | function | ×0 | ×0 | Starts a session of `role` and sends it the task as its first message. A harness or tool server that does not fit… | `packages/harness-bridge/src/roles/runRole.ts:25-61` |

<a id="interface-awaitHandoff"></a>

**`awaitHandoff`** · `packages/harness-bridge/src/roles/runRole.ts:107-126` · function · ×0 files · ×0 uses

```ts
export async function awaitHandoff(
  engine: Engine,
  session: SessionId,
  turn: TurnId,
  schema: JsonSchema,
  onUsage?: (usage: TurnUsage) => Awaitable<void>,
): Promise<TurnResult>
```

The result of a turn sent with `schema` as its output schema. When the output is missing or invalid, the agent is
asked for it once more; the turn stays failed when it gives none then either, or when asking fails.
`onUsage` gets what asking cost.

<a id="interface-runRole"></a>

**`runRole`** · `packages/harness-bridge/src/roles/runRole.ts:25-61` · function · ×0 files · ×0 uses

```ts
export async function runRole(engine: Engine, role: Role, run: RoleRunInput): Promise<RoleRun>
```

Starts a session of `role` and sends it the task as its first message. A harness or tool server that does not fit
rejects before a session exists.
