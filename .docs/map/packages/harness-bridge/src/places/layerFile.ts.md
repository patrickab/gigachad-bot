# `packages/harness-bridge/src/places/layerFile.ts`

Place files and role files read into `PlaceLayer` values (contract `places-internals`, format of contract `places`).…

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](../roles/loadRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readRoleChain`](#interface-readRoleChain) | function | ×2 | ×2 | Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers `null`… | `packages/harness-bridge/src/places/layerFile.ts:130-162` |
| [`parsePlaceFile`](#interface-parsePlaceFile) | function | ×1 | ×2 | Parse a place file's text; relative paths resolve against the folder of `source.path`. Throws `PlaceError` `invalid`… | `packages/harness-bridge/src/places/layerFile.ts:108-123` |
| [`roleFromChain`](#interface-roleFromChain) | function | ×1 | ×1 | Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one. Name, path and… | `packages/harness-bridge/src/places/layerFile.ts:168-189` |
| [`RoleChain`](#interface-RoleChain) | type | ×0 | ×0 |  | `packages/harness-bridge/src/places/layerFile.ts:95-105` |

<a id="interface-readRoleChain"></a>

**`readRoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:130-162` · function · ×2 files · ×2 uses

```ts
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readTextFromDisk,
): Promise<RoleChain>
```

Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers
`null` for a missing file. Throws `RoleError`: `not_found` (path: the missing file), `invalid` (a file's problems,
an include cycle, a chain that sets no `defaults.harness` or `defaults.model`).

<a id="interface-parsePlaceFile"></a>

**`parsePlaceFile`** · `packages/harness-bridge/src/places/layerFile.ts:108-123` · function · ×1 files · ×2 uses

```ts
export async function parsePlaceFile(
  text: string,
  source: Extract<PlaceSource, { place: "global" | "project" }>,
): Promise<PlaceLayer>
```

Parse a place file's text; relative paths resolve against the folder of `source.path`. Throws `PlaceError` `invalid` (path: `source.path`).

<a id="interface-roleFromChain"></a>

**`roleFromChain`** · `packages/harness-bridge/src/places/layerFile.ts:168-189` · function · ×1 files · ×1 uses

```ts
export function roleFromChain<H = unknown>(chain: RoleChain, layer: PlaceLayer): Role<H>
```

Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one.
Name, path and handoff are the chain's; defaults are the nearest of the chain; `worktree` is the layer's.

<a id="interface-RoleChain"></a>

**`RoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:95-105` · type · ×0 files · ×0 uses

```ts
export type RoleChain
```
