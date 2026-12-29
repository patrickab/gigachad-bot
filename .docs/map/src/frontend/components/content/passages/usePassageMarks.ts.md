# `src/frontend/components/content/passages/usePassageMarks.ts`

Highlights commented passages in a view and finds them again when its content changes.

Consumes:
- The browser's CSS Custom Highlight API
- Passage anchors and the container's shown text

Provides:
- The ranges of the comments found, for highlighting and hit testing
- Separate search per part of a container, such as the pages of a PDF

Facts:
- The DOM is left as it is
- Searches pause 250 ms between runs because a streaming reply changes a long conversation on every frame
- All containers share the page's one highlight per name
- A comment without a mark is about text that changed or is not drawn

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
| [`PassageScopes`](#interface-PassageScopes) | interface | ×2 | ×2 | The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn. | `src/frontend/components/content/passages/usePassageMarks.ts:38-42` |
| [`markAt`](#interface-markAt) | function | ×1 | ×2 | The mark under a point, the innermost (shortest) of several. | `src/frontend/components/content/passages/usePassageMarks.ts:114-117` |
| [`usePassageMarks`](#interface-usePassageMarks) | function | ×1 | ×1 | The marks of `comments` in `root`; a comment without one is about text that changed. | `src/frontend/components/content/passages/usePassageMarks.ts:64-111` |
| [`ACTIVE_MARK`](#interface-ACTIVE_MARK) | constant | ×0 | ×0 |  | `src/frontend/components/content/passages/usePassageMarks.ts:9` |
| [`MARK`](#interface-MARK) | constant | ×0 | ×0 |  | `src/frontend/components/content/passages/usePassageMarks.ts:8` |
| [`Mark`](#interface-Mark) | interface | ×0 | ×0 |  | `src/frontend/components/content/passages/usePassageMarks.ts:14` |

<a id="interface-PassageScopes"></a>

**`PassageScopes`** · `src/frontend/components/content/passages/usePassageMarks.ts:38-42` · interface · ×2 files · ×2 uses

```ts
export interface PassageScopes
```

The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn.

<a id="interface-markAt"></a>

**`markAt`** · `src/frontend/components/content/passages/usePassageMarks.ts:114-117` · function · ×1 files · ×2 uses

```ts
export function markAt(marks: readonly Mark[], x: number, y: number): Mark | null
```

The mark under a point, the innermost (shortest) of several.

<a id="interface-usePassageMarks"></a>

**`usePassageMarks`** · `src/frontend/components/content/passages/usePassageMarks.ts:64-111` · function · ×1 files · ×1 uses

```ts
export function usePassageMarks(root: HTMLElement, comments: readonly PassageComment[], activeId: string | null, scopes?: PassageScopes): readonly Mark[]
```

The marks of `comments` in `root`; a comment without one is about text that changed.

<a id="interface-ACTIVE_MARK"></a>

**`ACTIVE_MARK`** · `src/frontend/components/content/passages/usePassageMarks.ts:9` · constant · ×0 files · ×0 uses

```ts
export const ACTIVE_MARK
```

<a id="interface-MARK"></a>

**`MARK`** · `src/frontend/components/content/passages/usePassageMarks.ts:8` · constant · ×0 files · ×0 uses

```ts
export const MARK
```

<a id="interface-Mark"></a>

**`Mark`** · `src/frontend/components/content/passages/usePassageMarks.ts:14` · interface · ×0 files · ×0 uses

```ts
export interface Mark
```
