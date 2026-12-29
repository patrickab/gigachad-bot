# `packages/memory-store/ts/repo_map/checks`

Has agents check the map's notes and overviews against the source, and remembers what they checked and corrected.

Notes and overviews can hold wrong claims, so agents that did not write them compare them with the source and correct them. This directory chooses the pages, briefs those agents and decides whether their results count. When it is given an exploration (a stored collection of findings about the code), the agents also report problems of the code they read, and these are stored there.

A check of notes or of overviews first collects the agents an aborted run left open on that kind of page, then skips each page already checked with its present text and source. A page whose writing agent of this run, or whose checking agent, may still be running gets no other one and stays unchecked in this run. The others, except notes whose file is too large or not packed by Repomix, go in groups to agents started through the scout engine in `scouting`; overviews run from the deepest directory up. An agent answers with verdicts in the shape of a shared answer contract (`page_verdicts`), with an older factory as a JSON block at the end of its report. A verdict counts for a page when it fits the stored text, names existing source lines for its errors and a search when the text holds an absolute word, and the page's source did not change meanwhile; else the page gets one more agent or stays unchecked with a reason. Findings of a readable answer are kept either way, unless their exploration was deleted meanwhile. Each agent has one entry in a log in the map's store, which names its exploration and stays open from its start until its result is stored in one append.

## Boundaries

- Reading an answer (`verdicts.ts`) checks it against its contract; whether a verdict fits the stored page is decided in the check pass
- Imports nothing from `populate`, which runs it

## Where to change

- What a checking agent is told, or when its verdict counts: `packages/memory-store/ts/repo_map/checks/check-pass.ts`
- What makes a checked page need another check: `packages/memory-store/ts/repo_map/checks/records.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                       | Description |
| ------------------------------------------ | --- |
| [`check-pass.ts`](checks/check-pass.ts.md) | Has agents that did not write the map's notes and overviews check them against the source and correct them. |
| [`records.ts`](checks/records.ts.md)       | Remembers which pages of the repository map were checked, with which text and source, and which checks are still open. |
| [`types.ts`](checks/types.ts.md)           | Shared data shapes for checking the repository map's pages: page states, verdicts, corrections, options and outcomes. |
| [`verdicts.ts`](checks/verdicts.ts.md)     | Reads a checking agent's answer on map pages into typed verdicts and refuses a malformed one. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/scouting/`](scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CheckOutcome`](checks/types.ts.md#interface-CheckOutcome) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/checks/types.ts:100-107` |
| [`CheckPlan`](checks/types.ts.md#interface-CheckPlan) | interface | ×2 | ×4 | What a check would do. | `packages/memory-store/ts/repo_map/checks/types.ts:125-130` |
| [`CheckGroupOutcome`](checks/types.ts.md#interface-CheckGroupOutcome) | interface | ×1 | ×1 | The result of one job, or of one collected scout of an earlier run. | `packages/memory-store/ts/repo_map/checks/types.ts:86-98` |
| [`CheckPassOptions`](checks/types.ts.md#interface-CheckPassOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/checks/types.ts:109-122` |
| [`Correction`](checks/types.ts.md#interface-Correction) | interface | ×1 | ×2 | One wrong claim of a page and what replaced it. | `packages/memory-store/ts/repo_map/checks/types.ts:31-38` |
| [`ERROR_KINDS`](checks/types.ts.md#interface-ERROR_KINDS) | unknown | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:27` |
| [`PageKind`](checks/types.ts.md#interface-PageKind) | type | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/checks/types.ts:9` |
| [`SourceLine`](checks/types.ts.md#interface-SourceLine) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:21-25` |
| [`UncheckedPage`](checks/types.ts.md#interface-UncheckedPage) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:79-83` |
| [`WrongDocumentation`](checks/types.ts.md#interface-WrongDocumentation) | interface | ×1 | ×2 | A wrong docstring, comment or README line a scout met; listed, never changed. | `packages/memory-store/ts/repo_map/checks/types.ts:41-47` |
| [`checkNotes`](checks/check-pass.ts.md#interface-checkNotes) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/check-pass.ts:75-77` |
| [`checkOverviews`](checks/check-pass.ts.md#interface-checkOverviews) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/check-pass.ts:79-81` |
| [`planCheck`](checks/check-pass.ts.md#interface-planCheck) | function | ×1 | ×1 | What a check would do with the map as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/checks/check-pass.ts:84-94` |

**`CheckOutcome`** · `packages/memory-store/ts/repo_map/checks/types.ts:100-107` · interface · ×2 files · ×2 uses

```ts
export interface CheckOutcome
```

**`CheckPlan`** · `packages/memory-store/ts/repo_map/checks/types.ts:125-130` · interface · ×2 files · ×4 uses

```ts
export interface CheckPlan
```

What a check would do.

**`CheckGroupOutcome`** · `packages/memory-store/ts/repo_map/checks/types.ts:86-98` · interface · ×1 files · ×1 uses

```ts
export interface CheckGroupOutcome
```

The result of one job, or of one collected scout of an earlier run.

**`CheckPassOptions`** · `packages/memory-store/ts/repo_map/checks/types.ts:109-122` · interface · ×1 files · ×2 uses

```ts
export interface CheckPassOptions
```

**`Correction`** · `packages/memory-store/ts/repo_map/checks/types.ts:31-38` · interface · ×1 files · ×2 uses

```ts
export interface Correction
```

One wrong claim of a page and what replaced it.

**`ERROR_KINDS`** · `packages/memory-store/ts/repo_map/checks/types.ts:27` · unknown · ×1 files · ×1 uses

**`PageKind`** · `packages/memory-store/ts/repo_map/checks/types.ts:9` · type · ×1 files · ×3 uses

```ts
export type PageKind
```

**`SourceLine`** · `packages/memory-store/ts/repo_map/checks/types.ts:21-25` · interface · ×1 files · ×1 uses

```ts
export interface SourceLine
```

**`UncheckedPage`** · `packages/memory-store/ts/repo_map/checks/types.ts:79-83` · interface · ×1 files · ×1 uses

```ts
export interface UncheckedPage
```

**`WrongDocumentation`** · `packages/memory-store/ts/repo_map/checks/types.ts:41-47` · interface · ×1 files · ×2 uses

```ts
export interface WrongDocumentation
```

A wrong docstring, comment or README line a scout met; listed, never changed.

**`checkNotes`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function checkNotes(options: CheckPassOptions): Promise<CheckOutcome>
```

**`checkOverviews`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function checkOverviews(options: CheckPassOptions): Promise<CheckOutcome>
```

**`planCheck`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:84-94` · function · ×1 files · ×1 uses

```ts
export async function planCheck(kind: PageKind, options: PlanOptions): Promise<CheckPlan>
```

What a check would do with the map as it is now; scouts an aborted run left open are not waited for.
