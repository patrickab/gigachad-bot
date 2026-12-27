# `src/frontend/features/pi/findings/findingLevels.ts`

How findings rank: by impact when reported, by expected gain when an exploration searched for them.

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
| [`findingPath`](#interface-findingPath) | constant | ×2 | ×3 |  | `src/frontend/features/pi/findings/findingLevels.ts:66` |
| [`levelOf`](#interface-levelOf) | function | ×2 | ×5 |  | `src/frontend/features/pi/findings/findingLevels.ts:36-39` |
| [`FindingSource`](#interface-FindingSource) | type | ×1 | ×4 | Where findings come from: agents that met them while working, or an exploration that searched. | `src/frontend/features/pi/findings/findingLevels.ts:5` |
| [`OpenedFinding`](#interface-OpenedFinding) | interface | ×1 | ×1 | What a finding's content view opens, in one `path`. | `src/frontend/features/pi/findings/findingLevels.ts:60-64` |
| [`byCategory`](#interface-byCategory) | function | ×1 | ×1 | The findings of each category, the largest first. | `src/frontend/features/pi/findings/findingLevels.ts:53-57` |
| [`findingsOf`](#interface-findingsOf) | function | ×1 | ×1 | The findings of a source that were read, in the backend's order. | `src/frontend/features/pi/findings/findingLevels.ts:48-50` |
| [`isQuickWin`](#interface-isQuickWin) | function | ×1 | ×3 | Worth a lot for little work: a serious finding whose recommended solution is small, or a high gain at small complexity. | `src/frontend/features/pi/findings/findingLevels.ts:42-45` |
| [`levelsOf`](#interface-levelsOf) | constant | ×1 | ×2 |  | `src/frontend/features/pi/findings/findingLevels.ts:32` |
| [`parseFindingPath`](#interface-parseFindingPath) | function | ×1 | ×1 |  | `src/frontend/features/pi/findings/findingLevels.ts:68-71` |
| [`sourceOf`](#interface-sourceOf) | constant | ×1 | ×1 | Every repository keeps the reported ones in one log of this name, each exploration in its own. | `src/frontend/features/pi/findings/findingLevels.ts:16` |
| [`FindingLevel`](#interface-FindingLevel) | interface | ×0 | ×0 |  | `src/frontend/features/pi/findings/findingLevels.ts:7-13` |

<a id="interface-findingPath"></a>

**`findingPath`** · `src/frontend/features/pi/findings/findingLevels.ts:66` · constant · ×2 files · ×3 uses

```ts
export const findingPath
```

<a id="interface-levelOf"></a>

**`levelOf`** · `src/frontend/features/pi/findings/findingLevels.ts:36-39` · function · ×2 files · ×5 uses

```ts
export function levelOf(source: FindingSource, { impact, gain }: Ranked): FindingLevel
```

<a id="interface-FindingSource"></a>

**`FindingSource`** · `src/frontend/features/pi/findings/findingLevels.ts:5` · type · ×1 files · ×4 uses

```ts
export type FindingSource
```

Where findings come from: agents that met them while working, or an exploration that searched.

<a id="interface-OpenedFinding"></a>

**`OpenedFinding`** · `src/frontend/features/pi/findings/findingLevels.ts:60-64` · interface · ×1 files · ×1 uses

```ts
export interface OpenedFinding extends FindingRef
```

What a finding's content view opens, in one `path`.

<a id="interface-byCategory"></a>

**`byCategory`** · `src/frontend/features/pi/findings/findingLevels.ts:53-57` · function · ×1 files · ×1 uses

```ts
export function byCategory(findings: readonly FindingHead[]): [string, FindingHead[]][]
```

The findings of each category, the largest first.

<a id="interface-findingsOf"></a>

**`findingsOf`** · `src/frontend/features/pi/findings/findingLevels.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function findingsOf(source: FindingSource, { important, medium, explored }: FindingsPanel): FindingHead[]
```

The findings of a source that were read, in the backend's order.

<a id="interface-isQuickWin"></a>

**`isQuickWin`** · `src/frontend/features/pi/findings/findingLevels.ts:42-45` · function · ×1 files · ×3 uses

```ts
export function isQuickWin(source: FindingSource, { impact, gain, complexity, explanation }: Pick<FindingHead, "impact" | "gain" | "complexity" | "explanation">): boolean
```

Worth a lot for little work: a serious finding whose recommended solution is small, or a high gain at small complexity.

<a id="interface-levelsOf"></a>

**`levelsOf`** · `src/frontend/features/pi/findings/findingLevels.ts:32` · constant · ×1 files · ×2 uses

```ts
export const levelsOf
```

<a id="interface-parseFindingPath"></a>

**`parseFindingPath`** · `src/frontend/features/pi/findings/findingLevels.ts:68-71` · function · ×1 files · ×1 uses

```ts
export function parseFindingPath(path: string): OpenedFinding
```

<a id="interface-sourceOf"></a>

**`sourceOf`** · `src/frontend/features/pi/findings/findingLevels.ts:16` · constant · ×1 files · ×1 uses

```ts
export const sourceOf
```

Every repository keeps the reported ones in one log of this name, each exploration in its own.

<a id="interface-FindingLevel"></a>

**`FindingLevel`** · `src/frontend/features/pi/findings/findingLevels.ts:7-13` · interface · ×0 files · ×0 uses

```ts
export interface FindingLevel
```
