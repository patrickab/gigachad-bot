# `packages/harness-bridge/src/places/resolvePlace.ts`

`resolvePlace` (contract `places`): gathers a thread's layers, merges them and stamps the result with its config…

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](merge.ts.md)
- [`packages/harness-bridge/src/places/projectFile.ts`](projectFile.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolvePlace`](#interface-resolvePlace) | function | ×1 | ×0 |  | `packages/harness-bridge/src/places/resolvePlace.ts:35-49` |
| [`resolveRoleInPlaces`](#interface-resolveRoleInPlaces) | function | ×1 | ×1 | `runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick… | `packages/harness-bridge/src/places/resolvePlace.ts:52-65` |

<a id="interface-resolvePlace"></a>

**`resolvePlace`** · `packages/harness-bridge/src/places/resolvePlace.ts:35-49` · function · ×1 files · ×0 uses

```ts
export async function resolvePlace(
  cwd: string,
  deviations?: ThreadDeviations,
  options: ResolveOptions = {},
): Promise<ResolvedPlace>
```

<a id="interface-resolveRoleInPlaces"></a>

**`resolveRoleInPlaces`** · `packages/harness-bridge/src/places/resolvePlace.ts:52-65` · function · ×1 files · ×1 uses

```ts
export async function resolveRoleInPlaces(
  role: Role,
  cwd: string,
  deviations: ThreadDeviations,
  options: ResolveOptions,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

`runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick applies.
