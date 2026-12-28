# `packages/harness-bridge/src/roles/role.ts`

Types and errors of agent roles: a loaded role, the input for running it and the run's result.

A role is a reusable agent description; its handoff is the structured result the agent must return. These shapes connect loading a role file with starting a session from it.

Consumes:
- The engine contract's types, and the types of places and tool servers

Provides:
- The contract between loading a role and running it
- One error for a missing or invalid role file, another for a run that ends without a valid handoff

Invariants:
- Skill paths are absolute

Facts:
- A role need not come from a role file: the agent factory builds one in code and replaces its handoff schema before a run
- No run applies a role's additional finding categories
- `places.agent` is typed `never`: running a role applies no agent, and the type check refuses one, also in a prebuilt place options value
- The handoff type is carried by a member that never exists at runtime
- Leaving out `places` in the run input means only the role applies: no global or project settings are read
- Whether a session has a `beforeTool` hook is fixed when it is created, so hooks are part of the run input
- What a handoff asked for after the turn cost reaches the caller only through `onHandoffUsage`: no turn's usage holds it

## Directory

- [`packages/harness-bridge/src/roles/`](../roles.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/agentRole.ts`](../agents/agentRole.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](loadRole.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Role`](#interface-Role) | type | ×6 | ×12 | `H`: the type of the handoff the role asks for, or `string` for a role without one. | `packages/harness-bridge/src/roles/role.ts:25-57` |
| [`RoleError`](#interface-RoleError) | class | ×3 | ×7 | `issues` lists every problem of the file, each naming its field. | `packages/harness-bridge/src/roles/role.ts:88-97` |
| [`RoleRun`](#interface-RoleRun) | type | ×1 | ×1 |  | `packages/harness-bridge/src/roles/role.ts:83` |
| [`RoleRunError`](#interface-RoleRunError) | class | ×1 | ×2 | Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff. | `packages/harness-bridge/src/roles/role.ts:102-111` |
| [`RoleRunInput`](#interface-RoleRunInput) | type | ×1 | ×4 |  | `packages/harness-bridge/src/roles/role.ts:59-81` |
| [`RoleErrorCode`](#interface-RoleErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/roles/role.ts:85` |
| [`RoleRunErrorCode`](#interface-RoleRunErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/roles/role.ts:99` |

<a id="interface-Role"></a>

**`Role`** · `packages/harness-bridge/src/roles/role.ts:25-57` · type · ×6 files · ×12 uses

```ts
export type Role<H = unknown>
```

`H`: the type of the handoff the role asks for, or `string` for a role without one.

<a id="interface-RoleError"></a>

**`RoleError`** · `packages/harness-bridge/src/roles/role.ts:88-97` · class · ×3 files · ×7 uses

```ts
export class RoleError extends Error
```

`issues` lists every problem of the file, each naming its field.

<a id="interface-RoleRun"></a>

**`RoleRun`** · `packages/harness-bridge/src/roles/role.ts:83` · type · ×1 files · ×1 uses

```ts
export type RoleRun<H>
```

<a id="interface-RoleRunError"></a>

**`RoleRunError`** · `packages/harness-bridge/src/roles/role.ts:102-111` · class · ×1 files · ×2 uses

```ts
export class RoleRunError extends Error
```

Rejects `RoleRun.handoff` when the first turn does not complete with a valid handoff.

<a id="interface-RoleRunInput"></a>

**`RoleRunInput`** · `packages/harness-bridge/src/roles/role.ts:59-81` · type · ×1 files · ×4 uses

```ts
export type RoleRunInput
```

<a id="interface-RoleErrorCode"></a>

**`RoleErrorCode`** · `packages/harness-bridge/src/roles/role.ts:85` · type · ×0 files · ×0 uses

```ts
export type RoleErrorCode
```

<a id="interface-RoleRunErrorCode"></a>

**`RoleRunErrorCode`** · `packages/harness-bridge/src/roles/role.ts:99` · type · ×0 files · ×0 uses

```ts
export type RoleRunErrorCode
```
