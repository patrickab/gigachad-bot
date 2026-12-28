# `packages/memory-store/ts/repo_map/scouting/pack.ts`

Writes the files a scout (read-only agent) is to read as parts small enough for one read each.

Consumes:
- The `repomix` command and the map's content hashes and importers

Provides:
- Part files that start with each file's content hash, followed by the packed source
- The files of a group that no file of the map imports

Invariants:
- The pack is never `--compress`ed, since a scout must see whole source
- Parts are cut at line ends only, so joined they are the delivered text

Facts:
- A path that is no file of the map or has no content throws

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](../populate/fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeParts`](#interface-writeParts) | function | ×3 | ×4 | Writes `text` as part files `&lt;name>-001.txt`, ... into the existing `directory`; their paths in reading order. | `packages/memory-store/ts/repo_map/scouting/pack.ts:48-53` |
| [`writeGroupPack`](#interface-writeGroupPack) | function | ×2 | ×2 | Packs exactly `paths` into `packDirectory` (created). | `packages/memory-store/ts/repo_map/scouting/pack.ts:56-66` |
| [`PART_MAX_BYTES`](#interface-PART_MAX_BYTES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/pack.ts:19` |
| [`PART_MAX_LINES`](#interface-PART_MAX_LINES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/pack.ts:20` |
| [`splitIntoParts`](#interface-splitIntoParts) | function | ×0 | ×0 | Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a… | `packages/memory-store/ts/repo_map/scouting/pack.ts:27-45` |

<a id="interface-writeParts"></a>

**`writeParts`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:48-53` · function · ×3 files · ×4 uses

```ts
export async function writeParts(directory: string, name: string, text: string): Promise<string[]>
```

Writes `text` as part files `<name>-001.txt`, ... into the existing `directory`; their paths in reading order.

<a id="interface-writeGroupPack"></a>

**`writeGroupPack`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:56-66` · function · ×2 files · ×2 uses

```ts
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack>
```

Packs exactly `paths` into `packDirectory` (created).

<a id="interface-PART_MAX_BYTES"></a>

**`PART_MAX_BYTES`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:19` · constant · ×0 files · ×0 uses

```ts
export const PART_MAX_BYTES
```

<a id="interface-PART_MAX_LINES"></a>

**`PART_MAX_LINES`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:20` · constant · ×0 files · ×0 uses

```ts
export const PART_MAX_LINES
```

<a id="interface-splitIntoParts"></a>

**`splitIntoParts`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:27-45` · function · ×0 files · ×0 uses

```ts
export function splitIntoParts(text: string): string[]
```

Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a part of its own, uncut. Joined, the parts are `text`.
