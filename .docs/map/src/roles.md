# `src/roles`

?

## Parent

- [`src/`](../src.md)

## Contents

| Name                                  | Description |
| ------------------------------------- | --- |
| [`loadRole.ts`](roles/loadRole.ts.md) | `loadRole`: reads a `&lt;name>.role.md` file into a `Role` (contract `role-files`, section "Format"; `include` and `hide`… |
| [`role.ts`](roles/role.ts.md)         | Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes… |
| [`runRole.ts`](roles/runRole.ts.md)   | `runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract… |

## Imports from

- [`src/`](../src.md)
- [`src/places/`](places.md)
- [`src/tools/`](tools.md)

## Imported by

- [`src/`](../src.md)
- [`src/places/`](places.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](roles/role.ts.md#interface-Role) | type | ×3 | ×6 |  | `src/roles/role.ts:24-53` |
| [`RoleError`](roles/role.ts.md#interface-RoleError) | class | ×2 | ×5 | A role file that is missing or invalid; `issues` lists every problem, each naming its field. | `src/roles/role.ts:77-86` |

**`Role`** · `src/roles/role.ts:24-53` · type · ×3 files · ×6 uses

```ts
export type Role<H = unknown>
```

**`RoleError`** · `src/roles/role.ts:77-86` · class · ×2 files · ×5 uses

```ts
export class RoleError extends Error
```

A role file that is missing or invalid; `issues` lists every problem, each naming its field.
