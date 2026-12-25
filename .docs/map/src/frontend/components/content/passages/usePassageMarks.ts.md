# `src/frontend/components/content/passages/usePassageMarks.ts`

Highlights the commented passages of a container with the CSS Custom Highlight API: the content's DOM stays as it is,…

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](shownText.ts.md)

## Imported by

- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PassageScopes`](#interface-PassageScopes) | interface | ×2 | ×2 | The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn. | `src/frontend/components/content/passages/usePassageMarks.ts:40-44` |
| [`markAt`](#interface-markAt) | function | ×1 | ×2 | The mark under a point, the innermost (shortest) of several. | `src/frontend/components/content/passages/usePassageMarks.ts:116-119` |
| [`usePassageMarks`](#interface-usePassageMarks) | function | ×1 | ×1 | The marks of `comments` in `root`; a comment without one is about text that changed. | `src/frontend/components/content/passages/usePassageMarks.ts:66-113` |
| [`ACTIVE_MARK`](#interface-ACTIVE_MARK) | constant | ×0 | ×0 |  | `src/frontend/components/content/passages/usePassageMarks.ts:13` |
| [`MARK`](#interface-MARK) | constant | ×0 | ×0 |  | `src/frontend/components/content/passages/usePassageMarks.ts:12` |
| [`Mark`](#interface-Mark) | interface | ×0 | ×0 |  | `src/frontend/components/content/passages/usePassageMarks.ts:17` |

<a id="interface-PassageScopes"></a>

**`PassageScopes`** · `src/frontend/components/content/passages/usePassageMarks.ts:40-44` · interface · ×2 files · ×2 uses

```ts
export interface PassageScopes
```

The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn.

<a id="interface-markAt"></a>

**`markAt`** · `src/frontend/components/content/passages/usePassageMarks.ts:116-119` · function · ×1 files · ×2 uses

```ts
export function markAt(marks: readonly Mark[], x: number, y: number): Mark | null
```

The mark under a point, the innermost (shortest) of several.

<a id="interface-usePassageMarks"></a>

**`usePassageMarks`** · `src/frontend/components/content/passages/usePassageMarks.ts:66-113` · function · ×1 files · ×1 uses

```ts
export function usePassageMarks(root: HTMLElement, comments: readonly PassageComment[], activeId: string | null, scopes?: PassageScopes): readonly Mark[]
```

The marks of `comments` in `root`; a comment without one is about text that changed.

<a id="interface-ACTIVE_MARK"></a>

**`ACTIVE_MARK`** · `src/frontend/components/content/passages/usePassageMarks.ts:13` · constant · ×0 files · ×0 uses

```ts
export const ACTIVE_MARK
```

<a id="interface-MARK"></a>

**`MARK`** · `src/frontend/components/content/passages/usePassageMarks.ts:12` · constant · ×0 files · ×0 uses

```ts
export const MARK
```

<a id="interface-Mark"></a>

**`Mark`** · `src/frontend/components/content/passages/usePassageMarks.ts:17` · interface · ×0 files · ×0 uses

```ts
export interface Mark
```
