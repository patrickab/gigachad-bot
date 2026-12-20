# `src/roles/runRole.ts`

`runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract…

## Directory

- [`src/roles/`](../roles.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/roles/role.ts`](role.ts.md)
- [`src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runRole`](#interface-runRole) | function | ×0 | ×0 |  | `src/roles/runRole.ts:29-58` |

<a id="interface-runRole"></a>

**`runRole`** · `src/roles/runRole.ts:29-58` · function · ×0 files · ×0 uses

```ts
export async function runRole<H>(engine: Engine, role: Role<H>, run: RoleRunInput): Promise<RoleRun<H>>
```
