// Hooks that highlight code for display and follow its changes.
"use client"

import { useEffect, useMemo, useState } from "react"
import { createIncrementalHighlighter, highlightCode, type HighlightedLines } from "./syntaxHighlighting.ts"

/** Highlighted HTML of `code`, "" until the first highlight is ready or when Shiki fails to load. Changed code shows the previous HTML meanwhile. */
export function useHighlightedHtml(code: string, lang: string): string {
  const [html, setHtml] = useState("")

  useEffect(() => {
    let cancelled = false
    highlightCode(code, lang).then((result) => {
      if (!cancelled) setHtml(result)
    }).catch(() => {
      if (!cancelled) setHtml("")
    })
    return () => { cancelled = true }
  }, [code, lang])

  return html
}

/** Like `useHighlightedHtml` for code that grows at its end, such as a streamed fence. Null instead of "", also while not `enabled` and after a change of `lang` until its first highlight. */
export function useHighlightedLines(code: string, lang: string, enabled = true): HighlightedLines | null {
  const highlighter = useMemo(() => createIncrementalHighlighter(lang), [lang])
  const [result, setResult] = useState<{ highlighter: unknown; lines: HighlightedLines | null } | null>(null)

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    highlighter.highlight(code).then((lines) => {
      if (!cancelled) setResult({ highlighter, lines })
    }).catch(() => {
      if (!cancelled) setResult(null)
    })
    return () => { cancelled = true }
  }, [code, highlighter, enabled])

  return enabled && result?.highlighter === highlighter ? result.lines : null
}
