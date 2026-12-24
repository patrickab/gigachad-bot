# `packages/harness-bridge/src/roles`

?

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
- [`packages/harness-bridge/src/places/`](places.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](roles/role.ts.md#interface-Role) | type | ×3 | ×5 |  | `packages/harness-bridge/src/roles/role.ts:25-56` |
| [`RoleError`](roles/role.ts.md#interface-RoleError) | class | ×2 | ×5 | A role file that is missing or invalid; `issues` lists every problem, each naming its field. | `packages/harness-bridge/src/roles/role.ts:81-90` |

**`Role`** · `packages/harness-bridge/src/roles/role.ts:25-56` · type · ×3 files · ×5 uses

```ts
export type Role<H = unknown>
```

**`RoleError`** · `packages/harness-bridge/src/roles/role.ts:81-90` · class · ×2 files · ×5 uses

```ts
export class RoleError extends Error
```

A role file that is missing or invalid; `issues` lists every problem, each naming its field.
