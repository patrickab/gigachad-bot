# `packages/memory-store/ts/repo_map/populate/pack.ts`

Packs the source of a group of files into text parts small enough for an agent to read one per call.

A scout (a read-only agent) gets its whole material this way and does not have to open files one by one. The first part starts with each file's content hash, which the scout passes back when it writes the note.

Consumes:
- One map read for the whole group, for each file's content hash and importers; it leaves out a path that is no file of the map
- The repomix command, run in the repository

Provides:
- Part files in reading order, plus the files no file of the map imports as entry-point candidates
- Any other text written as numbered part files under a given name, used for the overview views and for what check, decoupling and judge scouts read

Invariants:
- Parts are cut at line ends only, and joined they equal the full text
- Header lines and entry-point candidates keep the order of the given paths, not the sorted order of the map read
- Repomix always writes into the pack directory; without an output path it writes into the repository
- Source is never compressed: the scout must see all of it

Facts:
- The part limits (48,000 bytes, 1,900 lines) stay below what one agent Read call returns (50 KB, 2,000 lines)
- A single line above the byte limit becomes a part of its own, uncut, so it exceeds the limit
- Packing a group creates its directory; writing any other text as parts needs an existing one
- Texts delivered into the same directory need different names, or their part files overwrite each other
- A file without content, or a path that is no file of the map, makes the whole pack fail with an error naming it
- The map is read once per group because each read needs the analysis of every source file of the repository, not only of the group's
- The content hashes are read before Repomix packs the files, so a file edited in between is packed with an outdated hash

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeParts`](#interface-writeParts) | function | ×4 | ×6 | Writes `text` as part files `&lt;name>-001.txt`, ... into the existing `directory`; their paths in reading order. | `packages/memory-store/ts/repo_map/populate/pack.ts:48-53` |
| [`writeGroupPack`](#interface-writeGroupPack) | function | ×2 | ×2 | Packs exactly `paths` into `packDirectory` (created). | `packages/memory-store/ts/repo_map/populate/pack.ts:56-66` |
| [`PART_MAX_BYTES`](#interface-PART_MAX_BYTES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/pack.ts:19` |
| [`PART_MAX_LINES`](#interface-PART_MAX_LINES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/pack.ts:20` |
| [`splitIntoParts`](#interface-splitIntoParts) | function | ×0 | ×0 | Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a… | `packages/memory-store/ts/repo_map/populate/pack.ts:27-45` |

<a id="interface-writeParts"></a>

**`writeParts`** · `packages/memory-store/ts/repo_map/populate/pack.ts:48-53` · function · ×4 files · ×6 uses

```ts
export async function writeParts(directory: string, name: string, text: string): Promise<string[]>
```

Writes `text` as part files `<name>-001.txt`, ... into the existing `directory`; their paths in reading order.

<a id="interface-writeGroupPack"></a>

**`writeGroupPack`** · `packages/memory-store/ts/repo_map/populate/pack.ts:56-66` · function · ×2 files · ×2 uses

```ts
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack>
```

Packs exactly `paths` into `packDirectory` (created).

<a id="interface-PART_MAX_BYTES"></a>

**`PART_MAX_BYTES`** · `packages/memory-store/ts/repo_map/populate/pack.ts:19` · constant · ×0 files · ×0 uses

```ts
export const PART_MAX_BYTES
```

<a id="interface-PART_MAX_LINES"></a>

**`PART_MAX_LINES`** · `packages/memory-store/ts/repo_map/populate/pack.ts:20` · constant · ×0 files · ×0 uses

```ts
export const PART_MAX_LINES
```

<a id="interface-splitIntoParts"></a>

**`splitIntoParts`** · `packages/memory-store/ts/repo_map/populate/pack.ts:27-45` · function · ×0 files · ×0 uses

```ts
export function splitIntoParts(text: string): string[]
```

Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a part of its own, uncut. Joined, the parts are `text`.
