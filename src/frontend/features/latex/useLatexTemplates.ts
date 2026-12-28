// The template set of a LaTeX root: its theme and slide primitives when it is a presentation.
"use client"

import { useEffect } from "react"
import type { ReportNotice } from "@/features/workbench/useWorkbenchNotice"
import { useLoaded } from "@/hooks/useLoaded"
import { loadLatexTemplates } from "@/lib/client"
import type { LatexTemplates } from "@/lib/domain/latex"
import { errorMessage } from "@/lib/utils"

const NOTICE_SOURCE = "slide templates"
const NOT_A_PRESENTATION: LatexTemplates = { theme: null, primitives: [] }

/** The template set of the LaTeX `root`, that of no presentation while it loads. A failed read goes to `report`. */
export function useLatexTemplates(root: string | null, report: ReportNotice): LatexTemplates {
  const { value, error } = useLoaded(root, loadLatexTemplates)
  const failure = error ? errorMessage(error, "Could not read the slide templates") : null
  useEffect(() => report(NOTICE_SOURCE, failure), [failure, report])
  return value ?? NOT_A_PRESENTATION
}
