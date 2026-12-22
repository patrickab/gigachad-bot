# `src/roles/runRole.ts`

`runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract…

## Directory

- [`src/roles/`](../roles.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/places/layer.ts`](../places/layer.ts.md)
- [`src/places/merge.ts`](../places/merge.ts.md)
- [`src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`src/places/types.ts`](../places/types.ts.md)
- [`src/roles/role.ts`](role.ts.md)
- [`src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runRole`](#interface-runRole) | function | ×0 | ×0 |  | `src/roles/runRole.ts:36-68` |

<a id="interface-runRole"></a>

**`runRole`** · `src/roles/runRole.ts:36-68` · function · ×0 files · ×0 uses

```ts
export async function runRole<H>(engine: Engine, role: Role<H>, run: RoleRunInput): Promise<RoleRun<H>>
```
