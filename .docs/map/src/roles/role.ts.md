# `src/roles/role.ts`

Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes…

## Directory

- [`src/roles/`](../roles.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)
- [`src/roles/loadRole.ts`](loadRole.ts.md)
- [`src/roles/runRole.ts`](runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](#interface-Role) | type | ×2 | ×10 |  | `src/roles/role.ts:23-50` |
| [`RoleError`](#interface-RoleError) | class | ×1 | ×6 | A role file that is missing or invalid; `issues` lists every problem, each naming its field. | `src/roles/role.ts:72-81` |
| [`RoleRun`](#interface-RoleRun) | type | ×1 | ×1 |  | `src/roles/role.ts:67` |
| [`RoleRunError`](#interface-RoleRunError) | class | ×1 | ×2 | Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff. | `src/roles/role.ts:86-95` |
| [`RoleRunInput`](#interface-RoleRunInput) | type | ×1 | ×2 |  | `src/roles/role.ts:52-65` |
| [`RoleErrorCode`](#interface-RoleErrorCode) | type | ×0 | ×0 |  | `src/roles/role.ts:69` |
| [`RoleRunErrorCode`](#interface-RoleRunErrorCode) | type | ×0 | ×0 |  | `src/roles/role.ts:83` |

<a id="interface-Role"></a>

**`Role`** · `src/roles/role.ts:23-50` · type · ×2 files · ×10 uses

```ts
export type Role<H = unknown>
```

<a id="interface-RoleError"></a>

**`RoleError`** · `src/roles/role.ts:72-81` · class · ×1 files · ×6 uses

```ts
export class RoleError extends Error
```

A role file that is missing or invalid; `issues` lists every problem, each naming its field.

<a id="interface-RoleRun"></a>

**`RoleRun`** · `src/roles/role.ts:67` · type · ×1 files · ×1 uses

```ts
export type RoleRun<H>
```

<a id="interface-RoleRunError"></a>

**`RoleRunError`** · `src/roles/role.ts:86-95` · class · ×1 files · ×2 uses

```ts
export class RoleRunError extends Error
```

Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff.

<a id="interface-RoleRunInput"></a>

**`RoleRunInput`** · `src/roles/role.ts:52-65` · type · ×1 files · ×2 uses

```ts
export type RoleRunInput
```

<a id="interface-RoleErrorCode"></a>

**`RoleErrorCode`** · `src/roles/role.ts:69` · type · ×0 files · ×0 uses

```ts
export type RoleErrorCode
```

<a id="interface-RoleRunErrorCode"></a>

**`RoleRunErrorCode`** · `src/roles/role.ts:83` · type · ×0 files · ×0 uses

```ts
export type RoleRunErrorCode
```
