# `packages/harness-bridge/src/roles/loadRole.ts`

Loads an agent role file, with the base roles it includes, into one ready-to-run role.

A role file (`<name>.role.md`) describes an agent: its prompt, tools, skills and default model. Callers load it here and hand the result to the code that starts a session from a role.

Consumes:
- The role file parser and the layer merge of the places code

Provides:
- A role with all includes merged: base items first, the nearest defaults, body and handoff winning

Invariants:
- Name and path are always those of the file asked for, never of a base role

Facts:
- A role without `include` skips the merge, so items it lists twice stay in the loaded role
- The handoff type parameter is the caller's claim and is not checked

## Directory

- [`packages/harness-bridge/src/roles/`](../roles.md)

## Imports

- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](../places/merge.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](role.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadRole`](#interface-loadRole) | function | ×0 | ×0 |  | `packages/harness-bridge/src/roles/loadRole.ts:12-17` |

<a id="interface-loadRole"></a>

**`loadRole`** · `packages/harness-bridge/src/roles/loadRole.ts:12-17` · function · ×0 files · ×0 uses

```ts
export async function loadRole<H = unknown>(path: string): Promise<Role<H>>
```
