# `src/roles/loadRole.ts`

`loadRole`: reads a `<name>.role.md` file into a `Role` (contract `role-files`, section "Format"). The frontmatter is…

## Directory

- [`src/roles/`](../roles.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/roles/role.ts`](role.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadRole`](#interface-loadRole) | function | ×0 | ×0 |  | `src/roles/loadRole.ts:75-109` |

<a id="interface-loadRole"></a>

**`loadRole`** · `src/roles/loadRole.ts:75-109` · function · ×0 files · ×0 uses

```ts
export async function loadRole<H = unknown>(path: string): Promise<Role<H>>
```
