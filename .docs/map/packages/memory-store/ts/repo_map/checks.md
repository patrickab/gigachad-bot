# `packages/memory-store/ts/repo_map/checks`

Has agents check the map's notes and overviews against the source, and remembers what they checked and corrected.

Notes and overviews can hold wrong claims, so agents that did not write them compare them with the source and correct them. This directory chooses the pages, briefs those agents and decides whether their results count. When it is given an exploration (a stored collection of findings about the code), the agents also report problems of the code they read, and these are stored there.

A check of notes or of overviews first collects the agents an aborted run left open on that kind of page, then skips each page already checked with its present text and source. A page whose writing agent of this run, or whose checking agent, may still be running gets no other one and stays unchecked in this run. The others, except notes whose file is too large or not packed by Repomix, go in groups to agents started through the scout engine in `scouting`; overviews run from the deepest directory up. An agent's report ends with a JSON block of verdicts, which counts for a page when it fits the stored text, names existing source lines for its errors and a search when the text holds an absolute word, and the page's source did not change meanwhile; else the page gets one more agent or stays unchecked with a reason; findings of a readable block are kept either way, unless their exploration was deleted meanwhile. Each agent has one entry in a log in the map's store, which names its exploration and stays open from its start until its result is stored in one append.

## Boundaries

- Reading verdicts checks the block's shape; whether a verdict fits the stored page is decided in the check pass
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
| [`verdicts.ts`](checks/verdicts.ts.md)     | Reads a checking agent's report on map pages into typed verdicts and refuses a malformed one. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CheckPlan`](checks/types.ts.md#interface-CheckPlan) | interface | ×2 | ×4 | What a check would do, for a dry run. | `packages/memory-store/ts/repo_map/checks/types.ts:129-134` |
| [`CheckGroupOutcome`](checks/types.ts.md#interface-CheckGroupOutcome) | interface | ×1 | ×1 | What one job, or one collected scout of an earlier run, settled. | `packages/memory-store/ts/repo_map/checks/types.ts:90-102` |
| [`CheckOutcome`](checks/types.ts.md#interface-CheckOutcome) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:104-111` |
| [`CheckPassOptions`](checks/types.ts.md#interface-CheckPassOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/checks/types.ts:113-126` |
| [`Correction`](checks/types.ts.md#interface-Correction) | interface | ×1 | ×2 | One wrong claim of a page and what replaced it. | `packages/memory-store/ts/repo_map/checks/types.ts:34-41` |
| [`ERROR_KINDS`](checks/types.ts.md#interface-ERROR_KINDS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:30` |
| [`PageKind`](checks/types.ts.md#interface-PageKind) | type | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/checks/types.ts:12` |
| [`SourceLine`](checks/types.ts.md#interface-SourceLine) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:24-28` |
| [`UncheckedPage`](checks/types.ts.md#interface-UncheckedPage) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:83-87` |
| [`WrongDocumentation`](checks/types.ts.md#interface-WrongDocumentation) | interface | ×1 | ×2 | A wrong docstring, comment or README line a scout met; listed, never changed. | `packages/memory-store/ts/repo_map/checks/types.ts:44-50` |
| [`checkNotes`](checks/check-pass.ts.md#interface-checkNotes) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/check-pass.ts:97-99` |
| [`checkOverviews`](checks/check-pass.ts.md#interface-checkOverviews) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/check-pass.ts:101-103` |
| [`planCheck`](checks/check-pass.ts.md#interface-planCheck) | function | ×1 | ×1 | What a check would do with the map as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/checks/check-pass.ts:106-116` |

**`CheckPlan`** · `packages/memory-store/ts/repo_map/checks/types.ts:129-134` · interface · ×2 files · ×4 uses

```ts
export interface CheckPlan
```

What a check would do, for a dry run.

**`CheckGroupOutcome`** · `packages/memory-store/ts/repo_map/checks/types.ts:90-102` · interface · ×1 files · ×1 uses

```ts
export interface CheckGroupOutcome
```

What one job, or one collected scout of an earlier run, settled.

**`CheckOutcome`** · `packages/memory-store/ts/repo_map/checks/types.ts:104-111` · interface · ×1 files · ×1 uses

```ts
export interface CheckOutcome
```

**`CheckPassOptions`** · `packages/memory-store/ts/repo_map/checks/types.ts:113-126` · interface · ×1 files · ×2 uses

```ts
export interface CheckPassOptions
```

**`Correction`** · `packages/memory-store/ts/repo_map/checks/types.ts:34-41` · interface · ×1 files · ×2 uses

```ts
export interface Correction
```

One wrong claim of a page and what replaced it.

**`ERROR_KINDS`** · `packages/memory-store/ts/repo_map/checks/types.ts:30` · constant · ×1 files · ×1 uses

```ts
export const ERROR_KINDS
```

**`PageKind`** · `packages/memory-store/ts/repo_map/checks/types.ts:12` · type · ×1 files · ×3 uses

```ts
export type PageKind
```

**`SourceLine`** · `packages/memory-store/ts/repo_map/checks/types.ts:24-28` · interface · ×1 files · ×1 uses

```ts
export interface SourceLine
```

**`UncheckedPage`** · `packages/memory-store/ts/repo_map/checks/types.ts:83-87` · interface · ×1 files · ×1 uses

```ts
export interface UncheckedPage
```

**`WrongDocumentation`** · `packages/memory-store/ts/repo_map/checks/types.ts:44-50` · interface · ×1 files · ×2 uses

```ts
export interface WrongDocumentation
```

A wrong docstring, comment or README line a scout met; listed, never changed.

**`checkNotes`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function checkNotes(options: CheckPassOptions): Promise<CheckOutcome>
```

**`checkOverviews`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:101-103` · function · ×1 files · ×1 uses

```ts
export function checkOverviews(options: CheckPassOptions): Promise<CheckOutcome>
```

**`planCheck`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:106-116` · function · ×1 files · ×1 uses

```ts
export async function planCheck(kind: PageKind, options: PlanOptions): Promise<CheckPlan>
```

What a check would do with the map as it is now; scouts an aborted run left open are not waited for.
