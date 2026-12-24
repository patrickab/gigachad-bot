# `src/frontend/features/latex/useSynctex.ts`

Lookups between LaTeX source lines and spots in the built PDF, both ways, plus where to insert the next slide.

SyncTeX is TeX's record of which source line produced which spot of the PDF. The LaTeX workbench uses these lookups to jump from the editor to the PDF, from a double-click in the PDF to the source, and to place the cursor after a chosen slide.

Consumes:
- Backend SyncTeX endpoints answering for the root document's latest build
- The workbench's notice line, which shows why a lookup found nothing

Provides:
- Only the latest request of each kind takes effect; earlier answers are dropped
- Every found PDF spot gets a new key, so revealing the same spot twice scrolls again

Invariants:
- Source lines are 1-based, source columns are 0-based UTF-8 byte offsets, PDF positions are points from the page's top-left corner
- Each kind of lookup reports under its own notice source, so its success clears only its own notice

State:
- The PDF spot to reveal, and the chosen slide gap together with its root, in component state

Facts:
- Status 404 (no match) and 403 (match in a file outside the mounts, e.g. a theme's) both read as an ordinary miss, not as an error
- The marked slide gap disappears by itself when the root changes
- The insertion line of a theme's chapter slide is its section command, or the last subsection command right below it, since it has no frame end

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/pdfText.ts`](../../components/content/pdf/pdfText.ts.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](../workbench/useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useLatestRequest.ts`](../../hooks/useLatestRequest.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useForwardSearch`](#interface-useForwardSearch) | function | ×1 | ×1 | SyncTeX forward search into the PDF the LaTeX `root` built: `reveal(path, line)` points `target` at the PDF spot of… | `src/frontend/features/latex/useSynctex.ts:30-47` |
| [`useInverseSearch`](#interface-useInverseSearch) | function | ×1 | ×1 | SyncTeX inverse search over the PDF the LaTeX `root` built: `reveal(page, x, y, word, onSource)` hands the source file,… | `src/frontend/features/latex/useSynctex.ts:56-72` |
| [`useSlideGap`](#interface-useSlideGap) | function | ×1 | ×1 | The insertion point of a presentation the LaTeX `root` builds: `choose(page, placeCursor)` hands `placeCursor` the line… | `src/frontend/features/latex/useSynctex.ts:82-109` |

<a id="interface-useForwardSearch"></a>

**`useForwardSearch`** · `src/frontend/features/latex/useSynctex.ts:30-47` · function · ×1 files · ×1 uses

```ts
export function useForwardSearch(root: string | null, report: ReportNotice)
```

SyncTeX forward search into the PDF the LaTeX `root` built: `reveal(path, line)` points `target` at the PDF spot of 1-based `line` of the source file at `path` and resolves whether it did.

- Every found spot gets a new `target.key`, so the same spot is revealed again
- Only the latest line is revealed, an answer to an earlier one is dropped
- A line that revealed nothing reports why, the next one that did clears it

<a id="interface-useInverseSearch"></a>

**`useInverseSearch`** · `src/frontend/features/latex/useSynctex.ts:56-72` · function · ×1 files · ×1 uses

```ts
export function useInverseSearch(root: string | null, report: ReportNotice)
```

SyncTeX inverse search over the PDF the LaTeX `root` built: `reveal(page, x, y, word, onSource)` hands the source file, 1-based line and 0-based UTF-8 byte column of that spot to `onSource`.

- `x`, `y` are PDF points from the top-left corner of 1-based `page`, `word` the double-clicked word there or the page's word nearest it (empty when none), which picks its own line of a beamer frame, and its clicked character the column
- Only the latest spot is revealed, an answer to an earlier one is dropped
- A spot that revealed nothing reports why, the next one that did clears it

<a id="interface-useSlideGap"></a>

**`useSlideGap`** · `src/frontend/features/latex/useSynctex.ts:82-109` · function · ×1 files · ×1 uses

```ts
export function useSlideGap(root: string | null, report: ReportNotice)
```

The insertion point of a presentation the LaTeX `root` builds: `choose(page, placeCursor)` hands `placeCursor` the line after the slide on 1-based `page`, so "Add slide" inserts the next frame there.

- The line is the slide's `\end{frame}`, for a theme's chapter slide its `\section` (and the subsections right below it)
- `marked` is the chosen page once the cursor is there, until `clear`, the next `choose` or another root
- Only the latest page is chosen, an answer to an earlier one is dropped
- A page that took no cursor reports why, the next one that did or `clear` clears it
