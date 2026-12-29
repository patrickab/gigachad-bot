# `src/frontend/features/pi/findings/findingLevels.ts`

Ranks findings by impact when reported and by expected gain when an exploration searched for them.

Consumes:
- The backend's finding heads and panel

Provides:
- The levels with labels and colours, the quick-win rule, grouping by category
- The path of an opened finding's view and its parsing

Facts:
- A finding counts as reported when its exploration name ends in `/reported`
- An unknown level falls to the lowest of its kind
- A quick win is high gain with small complexity when explored, and above medium impact with a small-effort recommended solution when reported
- The view path carries the closed reason because the finding's details lack it

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/FindingPage.tsx`](FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](FindingsOverview.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](snapFindingsView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findingPath`](#interface-findingPath) | constant | ×2 | ×3 |  | `src/frontend/features/pi/findings/findingLevels.ts:64` |
| [`levelOf`](#interface-levelOf) | function | ×2 | ×5 |  | `src/frontend/features/pi/findings/findingLevels.ts:35-38` |
| [`FindingSource`](#interface-FindingSource) | type | ×1 | ×4 | Reported by agents that met them while working, or explored by a run that searched for them. | `src/frontend/features/pi/findings/findingLevels.ts:5` |
| [`OpenedFinding`](#interface-OpenedFinding) | interface | ×1 | ×1 |  | `src/frontend/features/pi/findings/findingLevels.ts:58-62` |
| [`byCategory`](#interface-byCategory) | function | ×1 | ×1 | The largest category first. | `src/frontend/features/pi/findings/findingLevels.ts:52-56` |
| [`findingsOf`](#interface-findingsOf) | function | ×1 | ×1 | The ones read so far, in the backend's order. | `src/frontend/features/pi/findings/findingLevels.ts:47-49` |
| [`isQuickWin`](#interface-isQuickWin) | function | ×1 | ×3 | Worth a lot for little work. | `src/frontend/features/pi/findings/findingLevels.ts:41-44` |
| [`levelsOf`](#interface-levelsOf) | constant | ×1 | ×2 |  | `src/frontend/features/pi/findings/findingLevels.ts:31` |
| [`parseFindingPath`](#interface-parseFindingPath) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/findingLevels.ts:66-69` |
| [`sourceOf`](#interface-sourceOf) | constant | ×1 | ×1 | Every repository keeps the reported ones in one log of this name, each exploration in its own. | `src/frontend/features/pi/findings/findingLevels.ts:15` |
| [`FindingLevel`](#interface-FindingLevel) | interface | ×0 | ×0 |  | `src/frontend/features/pi/findings/findingLevels.ts:7-12` |

<a id="interface-findingPath"></a>

**`findingPath`** · `src/frontend/features/pi/findings/findingLevels.ts:64` · constant · ×2 files · ×3 uses

```ts
export const findingPath
```

<a id="interface-levelOf"></a>

**`levelOf`** · `src/frontend/features/pi/findings/findingLevels.ts:35-38` · function · ×2 files · ×5 uses

```ts
export function levelOf(source: FindingSource, { impact, gain }: Ranked): FindingLevel
```

<a id="interface-FindingSource"></a>

**`FindingSource`** · `src/frontend/features/pi/findings/findingLevels.ts:5` · type · ×1 files · ×4 uses

```ts
export type FindingSource
```

Reported by agents that met them while working, or explored by a run that searched for them.

<a id="interface-OpenedFinding"></a>

**`OpenedFinding`** · `src/frontend/features/pi/findings/findingLevels.ts:58-62` · interface · ×1 files · ×1 uses

```ts
export interface OpenedFinding extends FindingRef
```

<a id="interface-byCategory"></a>

**`byCategory`** · `src/frontend/features/pi/findings/findingLevels.ts:52-56` · function · ×1 files · ×1 uses

```ts
export function byCategory(findings: readonly FindingHead[]): [string, FindingHead[]][]
```

The largest category first.

<a id="interface-findingsOf"></a>

**`findingsOf`** · `src/frontend/features/pi/findings/findingLevels.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function findingsOf(source: FindingSource, { important, medium, explored }: FindingsPanel): FindingHead[]
```

The ones read so far, in the backend's order.

<a id="interface-isQuickWin"></a>

**`isQuickWin`** · `src/frontend/features/pi/findings/findingLevels.ts:41-44` · function · ×1 files · ×3 uses

```ts
export function isQuickWin(source: FindingSource, { impact, gain, complexity, explanation }: Pick<FindingHead, "impact" | "gain" | "complexity" | "explanation">): boolean
```

Worth a lot for little work.

<a id="interface-levelsOf"></a>

**`levelsOf`** · `src/frontend/features/pi/findings/findingLevels.ts:31` · constant · ×1 files · ×2 uses

```ts
export const levelsOf
```

<a id="interface-parseFindingPath"></a>

**`parseFindingPath`** · `src/frontend/features/pi/findings/findingLevels.ts:66-69` · function · ×1 files · ×1 uses

```ts
export function parseFindingPath(path: string): OpenedFinding
```

<a id="interface-sourceOf"></a>

**`sourceOf`** · `src/frontend/features/pi/findings/findingLevels.ts:15` · constant · ×1 files · ×1 uses

```ts
export const sourceOf
```

Every repository keeps the reported ones in one log of this name, each exploration in its own.

<a id="interface-FindingLevel"></a>

**`FindingLevel`** · `src/frontend/features/pi/findings/findingLevels.ts:7-12` · interface · ×0 files · ×0 uses

```ts
export interface FindingLevel
```
