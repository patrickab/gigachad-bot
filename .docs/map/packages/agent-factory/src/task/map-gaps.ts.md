# `packages/agent-factory/src/task/map-gaps.ts`

Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes.

The repository map (repo-map's notes and overviews that agents read) goes wrong when code changes without it. A coder's round asks here for changed files without a header comment, which opens no map store; a wave's map update asks for the stale overviews and notes, which return no task and refuse no task's merge.

Consumes:
- repo-map's file header comments read at a commit
- repo-map's directories read at a commit: every overview with its stale reasons
- repo-map's note states, read at a commit or on the working tree

Provides:
- The code files among a change's paths without a header comment
- The map pages a change leaves stale: overviews stale for a reason on its paths, and files whose note is stale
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
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`confirmCarriedNotes`](#interface-confirmCarriedNotes) | function | ×1 | ×1 | Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the… | `packages/agent-factory/src/task/map-gaps.ts:52-59` |
| [`headerlessFiles`](#interface-headerlessFiles) | function | ×1 | ×1 | The code files among `paths` without a header comment at `options.commit`, sorted. | `packages/agent-factory/src/task/map-gaps.ts:70-73` |
| [`overviewsUpFrom`](#interface-overviewsUpFrom) | function | ×1 | ×1 | `directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale. | `packages/agent-factory/src/task/map-gaps.ts:62-67` |
| [`staleMapPages`](#interface-staleMapPages) | function | ×1 | ×1 | The overviews and notes the change of `paths` leaves stale in the map of `repositoryDir` at `options.commit`. | `packages/agent-factory/src/task/map-gaps.ts:76-87` |
| [`StaleMapPages`](#interface-StaleMapPages) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/map-gaps.ts:21` |
| [`StaleOverview`](#interface-StaleOverview) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/map-gaps.ts:20` |
| [`staleNotes`](#interface-staleNotes) | function | ×0 | ×0 | The paths among `paths` whose note is stale, sorted; `options.commit` absent: the working tree. Paths that are no file… | `packages/agent-factory/src/task/map-gaps.ts:43-49` |

<a id="interface-confirmCarriedNotes"></a>

**`confirmCarriedNotes`** · `packages/agent-factory/src/task/map-gaps.ts:52-59` · function · ×1 files · ×1 uses

```ts
export async function confirmCarriedNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { author: Author }): Promise<string[]>
```

Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the confirmed paths.

<a id="interface-headerlessFiles"></a>

**`headerlessFiles`** · `packages/agent-factory/src/task/map-gaps.ts:70-73` · function · ×1 files · ×1 uses

```ts
export async function headerlessFiles(repositoryDir: string, paths: string[], options: { commit: string }): Promise<string[]>
```

The code files among `paths` without a header comment at `options.commit`, sorted.

<a id="interface-overviewsUpFrom"></a>

**`overviewsUpFrom`** · `packages/agent-factory/src/task/map-gaps.ts:62-67` · function · ×1 files · ×1 uses

```ts
export async function overviewsUpFrom(repositoryDir: string, directories: string[], options: StoreOptions & { commit: string }): Promise<DirectoryPath[]>
```

`directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale.

<a id="interface-staleMapPages"></a>

**`staleMapPages`** · `packages/agent-factory/src/task/map-gaps.ts:76-87` · function · ×1 files · ×1 uses

```ts
export async function staleMapPages(repositoryDir: string, paths: string[], options: StoreOptions & { commit: string }): Promise<StaleMapPages>
```

The overviews and notes the change of `paths` leaves stale in the map of `repositoryDir` at `options.commit`.

<a id="interface-StaleMapPages"></a>

**`StaleMapPages`** · `packages/agent-factory/src/task/map-gaps.ts:21` · type · ×0 files · ×0 uses

```ts
export type StaleMapPages
```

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
