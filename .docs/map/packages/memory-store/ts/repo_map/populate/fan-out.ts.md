# `packages/memory-store/ts/repo_map/populate/fan-out.ts`

Chooses the files that need a note and has scouts (read-only agents) write the notes, one scout per group of files.

This is the notes half of filling the map. It tells which files a populate run asks notes for, packs each group's source for its scout, writes the scout's instructions, and checks through the map which files really got a note; what is missing goes to one retry, unless the group's scout may still run.

Consumes:
- Groups of files sized for one scout
- The scout engine, which calls the factory and handles concurrency and the retry

Provides:
- The files that need a note, or in a rewrite every file of the map
- Per group the files written and missed and the scout runs, in group order

Invariants:
- Success is judged by the map's state, never by what a scout reports

Facts:
- A file with a header comment but no note is a candidate although its state is current: a header stores no content hash, so only a note gives a staleness check
- A file whose state is only `check` is no candidate
- In a rewrite a file that already had a note only counts as written once its note has another version: when that note was current before, its state cannot show that a scout skipped it
- In a rewrite the scout of a group in which a file already had a note is told never to confirm, since a confirmation creates a new version and would pass the check without a new text
- The instructions name the files no file of the map imports as candidates for an entry line, only when the pack has some
- A group's pack goes to group-<index> in the work directory, its retry's to the same name with -retry

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](../scouting/pack.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`populateGroups`](#interface-populateGroups) | function | ×1 | ×1 | Outcomes in group order. | `packages/memory-store/ts/repo_map/populate/fan-out.ts:35-50` |
| [`populationCandidates`](#interface-populationCandidates) | function | ×1 | ×1 | The sorted paths of the files that need a note, with `isRewrite` of all files. | `packages/memory-store/ts/repo_map/populate/fan-out.ts:29-32` |
| [`FanOutOptions`](#interface-FanOutOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/fan-out.ts:14-21` |
| [`MAX_CONCURRENT_SCOUTS`](../scouting/scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/scouting/scout-rounds.ts | `packages/memory-store/ts/repo_map/populate/fan-out.ts:12` |

<a id="interface-populateGroups"></a>

**`populateGroups`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:35-50` · function · ×1 files · ×1 uses

```ts
export async function populateGroups(options: FanOutOptions): Promise<GroupOutcome[]>
```

Outcomes in group order.

<a id="interface-populationCandidates"></a>

**`populationCandidates`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:29-32` · function · ×1 files · ×1 uses

```ts
export function populationCandidates(files: readonly FileEntry[], isRewrite: boolean): string[]
```

The sorted paths of the files that need a note, with `isRewrite` of all files.

<a id="interface-FanOutOptions"></a>

**`FanOutOptions`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:14-21` · interface · ×0 files · ×0 uses

```ts
export interface FanOutOptions
```

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS)
