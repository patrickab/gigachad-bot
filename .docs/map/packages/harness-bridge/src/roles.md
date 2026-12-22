# `packages/harness-bridge/src/roles`

?

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                  | Description |
| ------------------------------------- | --- |
| [`loadRole.ts`](roles/loadRole.ts.md) | `loadRole`: reads a `&lt;name>.role.md` file into a `Role` (contract `role-files`, section "Format"; `include` and `hide`… |
| [`role.ts`](roles/role.ts.md)         | Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes… |
| [`runRole.ts`](roles/runRole.ts.md)   | `runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract… |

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
| [`Role`](roles/role.ts.md#interface-Role) | type | ×3 | ×6 |  | `packages/harness-bridge/src/roles/role.ts:24-55` |
| [`RoleError`](roles/role.ts.md#interface-RoleError) | class | ×2 | ×5 | A role file that is missing or invalid; `issues` lists every problem, each naming its field. | `packages/harness-bridge/src/roles/role.ts:79-88` |

**`Role`** · `packages/harness-bridge/src/roles/role.ts:24-55` · type · ×3 files · ×6 uses

```ts
export type Role<H = unknown>
```

**`RoleError`** · `packages/harness-bridge/src/roles/role.ts:79-88` · class · ×2 files · ×5 uses

```ts
export class RoleError extends Error
```

A role file that is missing or invalid; `issues` lists every problem, each naming its field.
