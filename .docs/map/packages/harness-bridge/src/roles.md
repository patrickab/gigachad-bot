# `packages/harness-bridge/src/roles`

Loads reusable agent descriptions (roles) from files and starts agent sessions from them.

A role is a file `<name>.role.md` that describes an agent: its prompt, tools, skills and default model. A consumer can run such a role on any engine without assembling the session itself.

Loading merges the file with the base roles it includes, using the parser and merge of the neighbouring places code. Running merges the role with the run's model settings alone, without global, project or agent settings, and checks that the harness and the named tool servers fit, so a run refused there leaves no session behind. It then issues one grant per tool server, creates the session, binds the grants to it and sends the task as the first message; when any of these steps fails, the grants are revoked, but a session already created stays. The caller gets the session at once and a promise for the result of the first turn. Callers that send a turn with a required output schema can also wait for it here: when the output is missing or invalid, the agent is asked for it once more on engines that support this, but never after an error or an interrupt.

## Boundaries

- A role run completes no Pi extras: paths of extensions and files to copy go to the engine as the role file writes them

## Where to change

- Change what a role run checks, sends first or returns, or when a missing result is asked for again: `packages/harness-bridge/src/roles/role.ts`, `packages/harness-bridge/src/roles/runRole.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                  | Description |
| ------------------------------------- | --- |
| [`loadRole.ts`](roles/loadRole.ts.md) | Loads an agent role file, with the base roles it includes, into one ready-to-run role. |
| [`role.ts`](roles/role.ts.md)         | Types of agent roles: a loaded role, the input for running it, the run's answer and the role file error. |
| [`runRole.ts`](roles/runRole.ts.md)   | Starts an agent session from a role and sends its task, and asks again for a missing structured result. |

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
| [`Role`](roles/role.ts.md#interface-Role) | type | ×3 | ×6 |  | `packages/harness-bridge/src/roles/role.ts:19-46` |
| [`RoleError`](roles/role.ts.md#interface-RoleError) | class | ×1 | ×5 | `issues` lists every problem of the file, each naming its field. | `packages/harness-bridge/src/roles/role.ts:70-79` |

**`Role`** · `packages/harness-bridge/src/roles/role.ts:19-46` · type · ×3 files · ×6 uses

```ts
export type Role
```

**`RoleError`** · `packages/harness-bridge/src/roles/role.ts:70-79` · class · ×1 files · ×5 uses

```ts
export class RoleError extends Error
```

`issues` lists every problem of the file, each naming its field.
