# `packages/memory-store/ts/repo_map/checks/check-pass.ts`

The check pass: scouts that did not write a page compare it with the source, correct it and answer verdicts.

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
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](../populate/measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-views.ts`](../populate/overview-views.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](../populate/pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report-block.ts`](../populate/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](../populate/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/split.ts`](../populate/split.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)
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
