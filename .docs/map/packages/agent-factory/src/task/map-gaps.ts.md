# `packages/agent-factory/src/task/map-gaps.ts`

Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes.

The repository map (repo-map's notes and overviews that agents read) goes wrong when code changes without it. A coder's round asks here for changed files without a header comment; the stale overviews and notes are for a wave's map update and return no task.

Consumes:
- repo-map's directories read at a commit: every overview with its stale reasons, and every file's header comment
- repo-map's note states, read at a commit or on the working tree

Provides:
- The gaps of a change: code files without a header comment, overviews stale for a reason on its paths, files whose note is stale
- The overviews that rewriting given directories' overviews can make stale: theirs and those above them
- Confirmation of notes carried along by moved files, stored under the new path

Invariants:
- An overview counts as a gap only for a stale reason on a changed path or a directory holding one; a reason an earlier change left on the same path counts too
- Files outside the module tree (tests, ignored, deleted) are never a gap

Facts:
- A file without header reads as null and a path outside the module tree as undefined: only null is a gap
- repo-map calls a noted file without content stale: on the working tree a file removed from disk is therefore filtered out here
- A header comment is asked for only by file extension; markup, docs and data files never need one
- A directory without an overview is no gap

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imported by

- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mapGaps`](#interface-mapGaps) | function | ×2 | ×2 | The gaps the change of `paths` leaves in the map of `repositoryDir` at `options.commit`. | `packages/agent-factory/src/task/map-gaps.ts:70-82` |
| [`MapGaps`](#interface-MapGaps) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/map-gaps.ts:21` |
| [`confirmCarriedNotes`](#interface-confirmCarriedNotes) | function | ×1 | ×1 | Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the… | `packages/agent-factory/src/task/map-gaps.ts:52-59` |
| [`overviewsUpFrom`](#interface-overviewsUpFrom) | function | ×1 | ×1 | `directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale. | `packages/agent-factory/src/task/map-gaps.ts:62-67` |
| [`StaleOverview`](#interface-StaleOverview) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/map-gaps.ts:20` |
| [`staleNotes`](#interface-staleNotes) | function | ×0 | ×0 | The paths among `paths` whose note is stale, sorted; `options.commit` absent: the working tree. Paths that are no file… | `packages/agent-factory/src/task/map-gaps.ts:43-49` |

<a id="interface-mapGaps"></a>

**`mapGaps`** · `packages/agent-factory/src/task/map-gaps.ts:70-82` · function · ×2 files · ×2 uses

```ts
export async function mapGaps(repositoryDir: string, paths: string[], options: StoreOptions & { commit: string }): Promise<MapGaps>
```

The gaps the change of `paths` leaves in the map of `repositoryDir` at `options.commit`.

<a id="interface-MapGaps"></a>

**`MapGaps`** · `packages/agent-factory/src/task/map-gaps.ts:21` · type · ×1 files · ×1 uses

```ts
export type MapGaps
```

<a id="interface-confirmCarriedNotes"></a>

**`confirmCarriedNotes`** · `packages/agent-factory/src/task/map-gaps.ts:52-59` · function · ×1 files · ×1 uses

```ts
export async function confirmCarriedNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { author: Author }): Promise<string[]>
```

Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the confirmed paths.

<a id="interface-overviewsUpFrom"></a>

**`overviewsUpFrom`** · `packages/agent-factory/src/task/map-gaps.ts:62-67` · function · ×1 files · ×1 uses

```ts
export async function overviewsUpFrom(repositoryDir: string, directories: string[], options: StoreOptions & { commit: string }): Promise<DirectoryPath[]>
```

`directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale.

<a id="interface-StaleOverview"></a>

**`StaleOverview`** · `packages/agent-factory/src/task/map-gaps.ts:20` · type · ×0 files · ×0 uses

```ts
export type StaleOverview
```

<a id="interface-staleNotes"></a>

**`staleNotes`** · `packages/agent-factory/src/task/map-gaps.ts:43-49` · function · ×0 files · ×0 uses

```ts
export async function staleNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { commit?: string }): Promise<string[]>
```

The paths among `paths` whose note is stale, sorted; `options.commit` absent: the working tree.
Paths that are no file of the module tree (test files, excluded, deleted) are left out by `noteStates`.
