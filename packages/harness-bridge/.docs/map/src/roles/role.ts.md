# `src/roles/role.ts`

Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes…

## Directory

- [`src/roles/`](../roles.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/places/types.ts`](../places/types.ts.md)
- [`src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)
- [`src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`src/places/merge.ts`](../places/merge.ts.md)
- [`src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`src/roles/loadRole.ts`](loadRole.ts.md)
- [`src/roles/runRole.ts`](runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](#interface-Role) | type | ×5 | ×9 |  | `src/roles/role.ts:24-55` |
| [`RoleError`](#interface-RoleError) | class | ×2 | ×5 | A role file that is missing or invalid; `issues` lists every problem, each naming its field. | `src/roles/role.ts:79-88` |
| [`RoleRun`](#interface-RoleRun) | type | ×1 | ×1 |  | `src/roles/role.ts:74` |
| [`RoleRunError`](#interface-RoleRunError) | class | ×1 | ×2 | Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff. | `src/roles/role.ts:93-102` |
| [`RoleRunInput`](#interface-RoleRunInput) | type | ×1 | ×3 |  | `src/roles/role.ts:57-72` |
| [`RoleErrorCode`](#interface-RoleErrorCode) | type | ×0 | ×0 |  | `src/roles/role.ts:76` |
| [`RoleRunErrorCode`](#interface-RoleRunErrorCode) | type | ×0 | ×0 |  | `src/roles/role.ts:90` |

<a id="interface-Role"></a>

**`Role`** · `src/roles/role.ts:24-55` · type · ×5 files · ×9 uses

```ts
export type Role<H = unknown>
```

<a id="interface-RoleError"></a>

**`RoleError`** · `src/roles/role.ts:79-88` · class · ×2 files · ×5 uses

```ts
export class RoleError extends Error
```

A role file that is missing or invalid; `issues` lists every problem, each naming its field.

<a id="interface-RoleRun"></a>

**`RoleRun`** · `src/roles/role.ts:74` · type · ×1 files · ×1 uses

```ts
export type RoleRun<H>
```

<a id="interface-RoleRunError"></a>

**`RoleRunError`** · `src/roles/role.ts:93-102` · class · ×1 files · ×2 uses

```ts
export class RoleRunError extends Error
```

Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff.

<a id="interface-RoleRunInput"></a>

**`RoleRunInput`** · `src/roles/role.ts:57-72` · type · ×1 files · ×3 uses

```ts
export type RoleRunInput
```

<a id="interface-RoleErrorCode"></a>

**`RoleErrorCode`** · `src/roles/role.ts:76` · type · ×0 files · ×0 uses

```ts
export type RoleErrorCode
```

<a id="interface-RoleRunErrorCode"></a>

**`RoleRunErrorCode`** · `src/roles/role.ts:90` · type · ×0 files · ×0 uses

```ts
export type RoleRunErrorCode
```
