# `packages/harness-bridge/src/roles/role.ts`

Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes…

## Directory

- [`packages/harness-bridge/src/roles/`](../roles.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](loadRole.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](#interface-Role) | type | ×5 | ×8 |  | `packages/harness-bridge/src/roles/role.ts:23-54` |
| [`RoleError`](#interface-RoleError) | class | ×2 | ×5 | A role file that is missing or invalid; `issues` lists every problem, each naming its field. | `packages/harness-bridge/src/roles/role.ts:77-86` |
| [`RoleRun`](#interface-RoleRun) | type | ×1 | ×1 |  | `packages/harness-bridge/src/roles/role.ts:72` |
| [`RoleRunError`](#interface-RoleRunError) | class | ×1 | ×2 | Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff. | `packages/harness-bridge/src/roles/role.ts:91-100` |
| [`RoleRunInput`](#interface-RoleRunInput) | type | ×1 | ×3 |  | `packages/harness-bridge/src/roles/role.ts:56-70` |
| [`RoleErrorCode`](#interface-RoleErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/roles/role.ts:74` |
| [`RoleRunErrorCode`](#interface-RoleRunErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/roles/role.ts:88` |

<a id="interface-Role"></a>

**`Role`** · `packages/harness-bridge/src/roles/role.ts:23-54` · type · ×5 files · ×8 uses

```ts
export type Role<H = unknown>
```

<a id="interface-RoleError"></a>

**`RoleError`** · `packages/harness-bridge/src/roles/role.ts:77-86` · class · ×2 files · ×5 uses

```ts
export class RoleError extends Error
```

A role file that is missing or invalid; `issues` lists every problem, each naming its field.

<a id="interface-RoleRun"></a>

**`RoleRun`** · `packages/harness-bridge/src/roles/role.ts:72` · type · ×1 files · ×1 uses

```ts
export type RoleRun<H>
```

<a id="interface-RoleRunError"></a>

**`RoleRunError`** · `packages/harness-bridge/src/roles/role.ts:91-100` · class · ×1 files · ×2 uses

```ts
export class RoleRunError extends Error
```

Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff.

<a id="interface-RoleRunInput"></a>

**`RoleRunInput`** · `packages/harness-bridge/src/roles/role.ts:56-70` · type · ×1 files · ×3 uses

```ts
export type RoleRunInput
```

<a id="interface-RoleErrorCode"></a>

**`RoleErrorCode`** · `packages/harness-bridge/src/roles/role.ts:74` · type · ×0 files · ×0 uses

```ts
export type RoleErrorCode
```

<a id="interface-RoleRunErrorCode"></a>

**`RoleRunErrorCode`** · `packages/harness-bridge/src/roles/role.ts:88` · type · ×0 files · ×0 uses

```ts
export type RoleRunErrorCode
```
