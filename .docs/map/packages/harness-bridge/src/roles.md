# `packages/harness-bridge/src/roles`

Loads reusable agent descriptions (roles) from files and runs them as agent sessions that return a result.

A role is a file `<name>.role.md` that describes an agent: its prompt, tools, skills and default model, and optionally the structured result it must return, called its handoff. A consumer can run such a role on any engine without assembling the session itself.

Loading merges the file with the base roles it includes, using the parser and merge of the neighbouring places code. Running first checks that the engine, the structured output and the named tool servers fit, so a run refused there leaves no session behind. It then issues one grant per tool server, creates the session, binds the grants to it and sends task and briefing as the first message; when any of these steps fails, the grants are revoked, but a session already created stays. The caller gets the session at once and a promise for the handoff of the first turn, or for its last text when the role asks for no handoff. When the handoff is missing or invalid, the agent is asked for it once more on engines that support this, but never after an error or an interrupt; the promise fails when no valid result came.

## Boundaries

- Consumers are meant to use only a role's name, path, defaults, worktree and handoff flag, the other fields are for the runner; the agent factory also reads its handoff schema and server tools and replaces the schema before a run

## Where to change

- Change what a role run checks, sends first or returns, or when a missing result is asked for again: `packages/harness-bridge/src/roles/role.ts`, `packages/harness-bridge/src/roles/runRole.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                  | Description |
| ------------------------------------- | --- |
| [`loadRole.ts`](roles/loadRole.ts.md) | Loads an agent role file, with the base roles it includes, into one ready-to-run role. |
| [`role.ts`](roles/role.ts.md)         | Types and errors of agent roles: a loaded role, the input for running it and the run's result. |
| [`runRole.ts`](roles/runRole.ts.md)   | Starts an agent session from a role, sends its task and returns the role's structured result. |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/places/`](places.md)
- [`packages/harness-bridge/src/tools/`](tools.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/agents/`](agents.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](roles/role.ts.md#interface-Role) | type | ×4 | ×7 | `H`: the type of the handoff the role asks for, or `string` for a role without one. | `packages/harness-bridge/src/roles/role.ts:25-57` |
| [`RoleError`](roles/role.ts.md#interface-RoleError) | class | ×2 | ×6 | `issues` lists every problem of the file, each naming its field. | `packages/harness-bridge/src/roles/role.ts:88-97` |

**`Role`** · `packages/harness-bridge/src/roles/role.ts:25-57` · type · ×4 files · ×7 uses

```ts
export type Role<H = unknown>
```

`H`: the type of the handoff the role asks for, or `string` for a role without one.

**`RoleError`** · `packages/harness-bridge/src/roles/role.ts:88-97` · class · ×2 files · ×6 uses

```ts
export class RoleError extends Error
```

`issues` lists every problem of the file, each naming its field.
