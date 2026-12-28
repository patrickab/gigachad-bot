# `packages/harness-bridge/src/roles/runRole.ts`

Starts an agent session from a role, sends its task and returns the role's structured result.

This is how a consumer runs a role on any engine. It resolves the settings, gives the session access to the tool servers the role names, sends the first message and waits for the handoff, the result the role must return. When the turn's final message is no valid handoff, the agent is asked for it once more, so a slip in the format does not lose the run's work.

Consumes:
- A loaded role and an engine
- The consumer's running tool servers, matched by the names the role uses

Provides:
- The new session at once, and a promise for the handoff of the first turn
- The same wait with a second request for any turn sent with a schema, for callers that send turns themselves
- Without a handoff schema the result is the turn's last assistant text
- A last change of the resolved definition, tool server grants included, by the run's `adaptAgent` right before the session is created

Invariants:
- Harness, structured-output support and tool servers are checked before the session is created, so a refused run leaves none behind
- Task and briefing travel only in the first message; the runner puts neither into the agent definition, which keeps the prompt prefix cacheable
- Tool grants are bound to the session before the first message is sent
- Every grant is revoked when creating the session, a bind or the first send fails, and the caller gets that failure unchanged
- The run's own harness, model and thinking win over all other settings

Facts:
- Pi extension paths and files to copy are resolved only for a run with places; without places the extras go to the engine as the role writes them
- A failed bind or first send leaves the created session behind; only its grants are revoked
- The handoff is asked for again only when the output is missing or invalid, never after an `error` or an interrupt
- A harness without the `handoff` capability is not refused: the turn's own failure then stands
- A result got by asking again carries `usage: null`, and the cost of asking goes only to the usage callback, also when asking failed
- The handoff promise is marked handled at creation, so awaiting it late raises no unhandled rejection
- The output is not validated again here: the engine's result is trusted
- A failed turn counts as an invalid handoff unless its reason is `error`
- A throwing `adaptAgent` revokes the grants like a failed session creation
- A failing revoke is only logged: it shares its cause with a failing bind (the token state file) and must not hide the first error
- When asking again for the handoff fails with an engine error other than a missing capability, the failed result's message says so; status and reason stay

## Directory

- [`packages/harness-bridge/src/roles/`](../roles.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](../places/layer.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](role.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`awaitHandoff`](#interface-awaitHandoff) | function | ×0 | ×0 | The result of a turn sent with `schema` as its output schema. When the output is missing or invalid, the agent is asked… | `packages/harness-bridge/src/roles/runRole.ts:140-159` |
| [`runRole`](#interface-runRole) | function | ×0 | ×0 | Starts a session of `role` and sends it briefing and task as its first message. | `packages/harness-bridge/src/roles/runRole.ts:32-65` |

<a id="interface-awaitHandoff"></a>

**`awaitHandoff`** · `packages/harness-bridge/src/roles/runRole.ts:140-159` · function · ×0 files · ×0 uses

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

**`runRole`** · `packages/harness-bridge/src/roles/runRole.ts:32-65` · function · ×0 files · ×0 uses

```ts
export async function runRole<H>(engine: Engine, role: Role<H>, run: RoleRunInput): Promise<RoleRun<H>>
```

Starts a session of `role` and sends it briefing and task as its first message.
- A harness, capability or tool server that does not fit rejects before a session exists
- `handoff` settles when the first turn ended: the role's typed handoff, or the turn's last text for a role without
  one. It rejects `RoleRunError`
