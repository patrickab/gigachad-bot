# `packages/memory-store/ts/repo_map/checks/check-pass.ts`

Has agents that did not write the map's notes and overviews check them against the source and correct them.

Agents plan changes by the map, so a wrong claim in it does harm. `repo-map populate` runs this pass: it picks unchecked pages, starts scouts (exploring agents run through the factory command) on groups of them, and counts a page as checked when the scout's verdict fits what is stored. On request the same scouts also report problems in the code.

Consumes:
- The scout engine, which runs the scouts and gives refused pages one retry
- The check log, which says which pages are checked and which scouts an aborted run left open
- The JSON block at the end of a scout's report
- In an exploring run, the rules on findings and on the findings already known

Provides:
- Checked and unchecked pages with reasons, corrections, wrong documentation and the number of findings added
- A plan of what a check would do, which does not wait for scouts left open

Invariants:
- A scout is recorded before it is waited for and settled once it ended, so the next check of the same kind (notes or overviews) collects the recorded scouts an aborted run left open; an abort before the record loses that scout's result
- Findings are stored before the check is settled: an abort in between loads the report again, which skips the findings held, unless one was since resolved as fixed or obsolete
- A page whose check scout or writing scout may still run gets no other scout in this run
- Both scouts of a job are judged against the text from before the first one
- Overviews run one depth at a time, deepest first, each planned from the map as it is then

State:
- None of its own: open and settled checks live in the check log, findings in the exploration

Facts:
- A page whose source changed during the check is refused without a retry, since no retry could be accepted
- A page whose text holds only, never, every or always is refused when the verdict names no search for a counterexample
- `corrected` needs a changed text and a named error, `holds` needs the same text and none; evidence must be an existing line in the repository
- Findings for an exploration deleted meanwhile are dropped, else their scout would stay open and fail later runs
- When findings are asked for, a report without the list `findings` is unusable as a whole
- The request overrules two rules of the scout's standing prompt: trusting header comments and overviews, and writing a note for each file read
- The list of known findings is written once for each set of groups run, before their scouts, so a retry does not see findings added meanwhile

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](../explore/findings.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/directory-views.ts`](../scouting/directory-views.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](../scouting/pack.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-block.ts`](../scouting/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/split.ts`](../scouting/split.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkNotes`](#interface-checkNotes) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/check-pass.ts:97-99` |
| [`checkOverviews`](#interface-checkOverviews) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/check-pass.ts:101-103` |
| [`planCheck`](#interface-planCheck) | function | ×1 | ×1 | What a check would do with the map as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/checks/check-pass.ts:106-116` |

<a id="interface-checkNotes"></a>

**`checkNotes`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function checkNotes(options: CheckPassOptions): Promise<CheckOutcome>
```

<a id="interface-checkOverviews"></a>

**`checkOverviews`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:101-103` · function · ×1 files · ×1 uses

```ts
export function checkOverviews(options: CheckPassOptions): Promise<CheckOutcome>
```

<a id="interface-planCheck"></a>

**`planCheck`** · `packages/memory-store/ts/repo_map/checks/check-pass.ts:106-116` · function · ×1 files · ×1 uses

```ts
export async function planCheck(kind: PageKind, options: PlanOptions): Promise<CheckPlan>
```

What a check would do with the map as it is now; scouts an aborted run left open are not waited for.
