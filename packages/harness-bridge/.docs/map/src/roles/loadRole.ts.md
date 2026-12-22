# `src/roles/loadRole.ts`

`loadRole`: reads a `<name>.role.md` file into a `Role` (contract `role-files`, section "Format"; `include` and `hide`…

## Directory

- [`src/roles/`](../roles.md)

## Imports

- [`src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`src/places/merge.ts`](../places/merge.ts.md)
- [`src/roles/role.ts`](role.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadRole`](#interface-loadRole) | function | ×0 | ×0 |  | `src/roles/loadRole.ts:12-17` |

<a id="interface-loadRole"></a>

**`loadRole`** · `src/roles/loadRole.ts:12-17` · function · ×0 files · ×0 uses

```ts
export async function loadRole<H = unknown>(path: string): Promise<Role<H>>
```
