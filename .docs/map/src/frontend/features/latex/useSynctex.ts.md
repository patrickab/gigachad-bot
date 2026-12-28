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
- Within a beamer frame the double-clicked word, or the nearest one, picks its own source line, and the clicked character picks the column (`lib/host_files/synctex.py`)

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
| [`useForwardSearch`](#interface-useForwardSearch) | function | ×1 | ×1 | `reveal(path, line)` points `target` at the PDF spot of that 1-based source line and resolves whether it did. | `src/frontend/features/latex/useSynctex.ts:24-41` |
| [`useInverseSearch`](#interface-useInverseSearch) | function | ×1 | ×1 | `reveal` hands `onSource` the source file, 1-based line and 0-based UTF-8 byte column of a spot on the PDF. `x` and `y`… | `src/frontend/features/latex/useSynctex.ts:47-63` |
| [`useSlideGap`](#interface-useSlideGap) | function | ×1 | ×1 | Where the next slide goes: `choose(page, placeCursor)` hands `placeCursor` the line after the slide on 1-based `page`.… | `src/frontend/features/latex/useSynctex.ts:69-96` |

<a id="interface-useForwardSearch"></a>

**`useForwardSearch`** · `src/frontend/features/latex/useSynctex.ts:24-41` · function · ×1 files · ×1 uses

```ts
export function useForwardSearch(root: string | null, report: ReportNotice)
```

`reveal(path, line)` points `target` at the PDF spot of that 1-based source line and resolves whether it did.

<a id="interface-useInverseSearch"></a>

**`useInverseSearch`** · `src/frontend/features/latex/useSynctex.ts:47-63` · function · ×1 files · ×1 uses

```ts
export function useInverseSearch(root: string | null, report: ReportNotice)
```

`reveal` hands `onSource` the source file, 1-based line and 0-based UTF-8 byte column of a spot on the PDF.
`x` and `y` are PDF points from the top-left corner of 1-based `page`.

<a id="interface-useSlideGap"></a>

**`useSlideGap`** · `src/frontend/features/latex/useSynctex.ts:69-96` · function · ×1 files · ×1 uses

```ts
export function useSlideGap(root: string | null, report: ReportNotice)
```

Where the next slide goes: `choose(page, placeCursor)` hands `placeCursor` the line after the slide on 1-based `page`.
`marked` is that page until `clear`, the next `choose` or another root.
