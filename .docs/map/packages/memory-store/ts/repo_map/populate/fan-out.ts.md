# `packages/memory-store/ts/repo_map/populate/fan-out.ts`

Has scouts (read-only agents) write the file notes of a populate run, one scout per group of files.

This is the notes half of filling the map. It packs each group's source for its scout, writes the scout's instructions, and checks through the map which files really got a note; what is missing goes to one retry.

Consumes:
- Groups of files sized for one scout
- The scout engine, which calls the factory and handles concurrency and the retry

Provides:
- Per group the files written and missed and the scout runs, in group order
- The full instruction text a note-writing scout receives

Invariants:
- Success is judged by the map's state, never by what a scout reports

Facts:
- In a rewrite a file only counts as written once its note has another version: it was already current before, so its state cannot show that a scout skipped it
- A rewrite tells scouts never to confirm, since a confirmation creates a new version and would pass the check without a new text
- The instructions name the files nothing imports as candidates for an entry line, only when the pack has some
- A group's pack goes to group-<index> in the work directory, its retry's to the same name with -retry

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`populateGroups`](#interface-populateGroups) | function | ×1 | ×1 | Packs every group, runs one scout per group, checks, retries once per group with missed files, checks again. Outcomes… | `packages/memory-store/ts/repo_map/populate/fan-out.ts:31-46` |
| [`FanOutOptions`](#interface-FanOutOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/fan-out.ts:21-28` |
| [`MAX_CONCURRENT_SCOUTS`](scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/populate/scout-rounds.ts | `packages/memory-store/ts/repo_map/populate/fan-out.ts:19` |
| [`scoutConcern`](#interface-scoutConcern) | function | ×0 | ×0 | The whole text a scout gets; isRewrite: some of the files have notes the scout must replace. | `packages/memory-store/ts/repo_map/populate/fan-out.ts:49-67` |

<a id="interface-populateGroups"></a>

**`populateGroups`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:31-46` · function · ×1 files · ×1 uses

```ts
export async function populateGroups(options: FanOutOptions): Promise<GroupOutcome[]>
```

Packs every group, runs one scout per group, checks, retries once per group with missed files, checks again. Outcomes in group order.

<a id="interface-FanOutOptions"></a>

**`FanOutOptions`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:21-28` · interface · ×0 files · ×0 uses

```ts
export interface FanOutOptions
```

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS)

<a id="interface-scoutConcern"></a>

**`scoutConcern`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:49-67` · function · ×0 files · ×0 uses

```ts
export function scoutConcern(paths: readonly string[], pack: GroupPack, isRewrite: boolean): string
```

The whole text a scout gets; isRewrite: some of the files have notes the scout must replace.
