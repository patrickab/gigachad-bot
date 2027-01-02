// Builds a LaTeX project's root on demand and whenever a file in its folder changes; builds never overlap.
"use client"

import { useCallback, useMemo, useState } from "react"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { ApiError, buildLatex, fileViewerRawUrl } from "@/lib/client"
import type { LatexBuild } from "@/lib/domain/latex"
import { errorMessage } from "@/lib/utils"
import { readOneAtATime } from "@/lib/domain/readOneAtATime"

const SERVICE_UNAVAILABLE = 503

/** Why no build could run at all: `notInstalled` when the backend has no `latexmk`. */
export interface LatexFailure {
  message: string
  notInstalled: boolean
}

export interface LatexBuildState {
  building: boolean
  /** The last build that ran, null before the first. */
  result: LatexBuild | null
  failure: LatexFailure | null
  /** Raw URL of the latest good PDF. Null while there is none. */
  pdfUrl: string | null
}

interface InternalState extends Omit<LatexBuildState, "pdfUrl"> {
  pdfPath: string | null
  root: string | null
}

const initialState = (root: string | null): InternalState => ({ building: false, result: null, failure: null, pdfPath: null, root })

/**
 * Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes, build output aside.
 *
 * - `trigger()` resolves when a build started after the call has finished; extra triggers collapse into one follow-up
 * - Without a `root` nothing builds; another `root` starts without the old PDF
 * - A failed build keeps the last good PDF: an error reply is a result with `ok: false`, a failed request a `failure`
 */
export function useLatexBuild(root: string | null, { folder }: { folder: string }): LatexBuildState & { trigger: () => Promise<void> } {
  const [stored, setState] = useState(() => initialState(root))
  const state = stored.root === root ? stored : initialState(root)
  if (stored !== state) setState(state)

  const run = useCallback(async () => {
    if (root === null) return
    setState((current) => current.root === root ? { ...current, building: true } : current)
    try {
      const result = await buildLatex(root)
      setState((current) => current.root !== root ? current : {
        root,
        building: false,
        result,
        failure: null,
        pdfPath: result.pdf_path ?? current.pdfPath,
      })
    } catch (error) {
      const notInstalled = error instanceof ApiError && error.status === SERVICE_UNAVAILABLE
      setState((current) => current.root !== root ? current : { ...current, building: false, failure: { message: errorMessage(error, "Build failed"), notInstalled } })
    }
  }, [root])
  const trigger = useMemo(() => readOneAtATime(run), [run])
  useFollowFiles([], () => { void trigger() }, root === null ? [] : [folder])

  const pdfUrl = state.pdfPath ? fileViewerRawUrl(state.pdfPath) : null
  return { building: state.building, result: state.result, failure: state.failure, pdfUrl, trigger }
}
