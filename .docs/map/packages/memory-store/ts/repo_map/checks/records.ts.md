# `packages/memory-store/ts/repo_map/checks/records.ts`

Remembers which pages of the repository map were checked, with which text and source, and which checks are still open.

Without this memory a check run would check unchanged pages again and lose what an aborted run had started. A page is a file's note or a directory's overview.

Consumes:
- Stored notes and overviews and the content hashes of the map's files
- The log of scouting jobs, which stores the checks in the repository's map store

Provides:
- Whether a page counts as checked with the text and source it has now
- Open and settled checks in the order they were started

Invariants:
- A check counts for exactly the text and source the page had when its verdict was accepted, so for a corrected page the corrected text
- A scout's checked pages, corrections and wrong documentation are stored in one append, together or not at all
- A scout is recorded once; settling one without an open check throws
- The log is read before each append, so a malformed log fails the write and is not rewritten; an unterminated last line is no such fault, the append cuts it off

State:
- `checks.jsonl` in the repository's store directory, one item per checking scout, open while its settlement is null

Facts:
- Changing what a digest is computed from makes the stored checks count no longer
- An overview's source digest covers the files of the map at any depth below the directory, so one changed file unchecks the overviews of all directories above it
- Digests hold no version, author or time, so confirming a page keeps it checked
- A noted file that is missing on disk is left out, as there is no source to compare with

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/job-log.ts`](../scouting/job-log.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](check-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isChecked`](#interface-isChecked) | function | ×1 | ×1 | Whether a settled check covers `page` with the text and source it has now. | `packages/memory-store/ts/repo_map/checks/records.ts:112-119` |
| [`readCheckLog`](#interface-readCheckLog) | function | ×1 | ×3 | The open and the settled checks, each in the order they were started. | `packages/memory-store/ts/repo_map/checks/records.ts:91-99` |
| [`readPageStates`](#interface-readPageStates) | function | ×1 | ×2 | Every stored page of `kind` whose file or directory is in the map of the working tree now, by path. | `packages/memory-store/ts/repo_map/checks/records.ts:49-62` |
| [`recordStartedCheck`](#interface-recordStartedCheck) | function | ×1 | ×1 | Remember a scout as open; throws when the log already holds a check of it. | `packages/memory-store/ts/repo_map/checks/records.ts:102-104` |
| [`settleCheck`](#interface-settleCheck) | function | ×1 | ×1 | Close the started check of the scout; throws when it has no open one. | `packages/memory-store/ts/repo_map/checks/records.ts:107-109` |

<a id="interface-isChecked"></a>

**`isChecked`** · `packages/memory-store/ts/repo_map/checks/records.ts:112-119` · function · ×1 files · ×1 uses

```ts
export function isChecked(page: PageState, settled: readonly SettledCheck[]): boolean
```

Whether a settled check covers `page` with the text and source it has now.

<a id="interface-readCheckLog"></a>

**`readCheckLog`** · `packages/memory-store/ts/repo_map/checks/records.ts:91-99` · function · ×1 files · ×3 uses

```ts
export async function readCheckLog(store: ResolvedStore): Promise<{ open: StartedCheck[]; settled: SettledCheck[] }>
```

The open and the settled checks, each in the order they were started.

<a id="interface-readPageStates"></a>

**`readPageStates`** · `packages/memory-store/ts/repo_map/checks/records.ts:49-62` · function · ×1 files · ×2 uses

```ts
export async function readPageStates(repositoryDir: string, kind: PageKind): Promise<Map<string, PageState>>
```

Every stored page of `kind` whose file or directory is in the map of the working tree now, by path.

<a id="interface-recordStartedCheck"></a>

**`recordStartedCheck`** · `packages/memory-store/ts/repo_map/checks/records.ts:102-104` · function · ×1 files · ×1 uses

```ts
export async function recordStartedCheck(store: ResolvedStore, { scoutId, pages, exploration }: StartedCheck): Promise<void>
```

Remember a scout as open; throws when the log already holds a check of it.

<a id="interface-settleCheck"></a>

**`settleCheck`** · `packages/memory-store/ts/repo_map/checks/records.ts:107-109` · function · ×1 files · ×1 uses

```ts
export async function settleCheck(store: ResolvedStore, { scoutId, checked, corrections, wrongDocumentation }: SettledCheck): Promise<void>
```

Close the started check of the scout; throws when it has no open one.
