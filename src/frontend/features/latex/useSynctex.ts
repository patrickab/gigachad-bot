// SyncTeX forward and inverse search between LaTeX sources and the built PDF.
"use client"

import { useState } from "react"
import type { PdfReveal } from "@/components/content/PdfViewer"
import type { PdfWord } from "@/components/content/pdf/pdfText"
import type { ReportNotice } from "@/features/workbench/useWorkbenchNotice"
import { useLatestRequest } from "@/hooks/useLatestRequest"
import { ApiError, findSlideEnd, findSynctexSource, findSynctexView } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

/** Notice sources: a lookup's success clears only the notice of its own kind. */
const FORWARD_SEARCH = "forward search"
const INVERSE_SEARCH = "inverse search"
const SLIDE_GAP = "slide gap"

/** `miss` for no match: SyncTeX knows none (404) or it lies in a file outside the mounts, e.g. a theme's (403). */
function synctexNotice(cause: unknown, miss: string, fallback: string): string {
  const missed = cause instanceof ApiError && (cause.status === 404 || cause.status === 403)
  return missed ? miss : errorMessage(cause, fallback)
}

/** `reveal(path, line)` points `target` at the PDF spot of that 1-based source line and resolves whether it did. */
export function useForwardSearch(root: string | null, report: ReportNotice) {
  const [target, setTarget] = useState<PdfReveal | undefined>(undefined)
  const { run } = useLatestRequest()

  const reveal = async (path: string, line: number) => {
    if (root === null) return false
    return run(
      findSynctexView(root, path, line),
      (spot) => {
        report(FORWARD_SEARCH, null)
        setTarget((shown) => ({ page: spot.page, y: spot.y, words: spot.words, key: (shown?.key ?? 0) + 1 }))
      },
      (cause) => report(FORWARD_SEARCH, synctexNotice(cause, "No PDF spot for this line", "Could not find the PDF spot")),
    )
  }

  return { reveal, target }
}

/**
 * `reveal` hands `onSource` the source file, 1-based line and 0-based UTF-8 byte column of a spot on the PDF.
 * `x` and `y` are PDF points from the top-left corner of 1-based `page`.
 */
export function useInverseSearch(root: string | null, report: ReportNotice) {
  const { run } = useLatestRequest()

  const reveal = (page: number, x: number, y: number, word: PdfWord, onSource: (path: string, line: number, column: number) => void) => {
    if (root === null) return
    void run(
      findSynctexSource(root, page, x, y, word.text, word.offset, word.occurrence),
      (source) => {
        report(INVERSE_SEARCH, null)
        onSource(source.path, source.line, source.column)
      },
      (cause) => report(INVERSE_SEARCH, synctexNotice(cause, "No source line for this spot", "Could not find the source line")),
    )
  }

  return { reveal }
}

/**
 * Where the next slide goes: `choose(page, placeCursor)` hands `placeCursor` the line after the slide on 1-based `page`.
 * `marked` is that page until `clear`, the next `choose` or another root.
 */
export function useSlideGap(root: string | null, report: ReportNotice) {
  const [chosen, setChosen] = useState<{ root: string; page: number } | null>(null)
  const { run, cancel } = useLatestRequest()

  const choose = (page: number, placeCursor: (path: string, line: number) => void) => {
    if (root === null) return
    void run(
      findSlideEnd(root, page),
      (end) => {
        report(SLIDE_GAP, null)
        placeCursor(end.path, end.line)
        setChosen({ root, page })
      },
      (cause) => {
        setChosen(null)
        report(SLIDE_GAP, synctexNotice(cause, "No slide to insert after", "Could not find the slide"))
      },
    )
  }

  const clear = () => {
    cancel()
    setChosen(null)
    report(SLIDE_GAP, null)
  }

  return { marked: chosen?.root === root ? chosen.page : null, choose, clear }
}
