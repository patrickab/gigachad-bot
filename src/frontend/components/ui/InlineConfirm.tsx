// A yes/no question in one line, shown in place of a dialog, e.g. before a delete.
// - The question takes focus, so Enter confirms at once; Enter on a focused answer button is left to that button
// - Escape goes through the shared layers of hooks/useEscapeLayer.ts
"use client"

import { useEffect, useRef } from "react"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

const ANSWER_CLASS = "rounded px-1 text-ink-muted hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-50"

/** One-line yes/no question: Enter on the question answers yes, Escape no, both answers are also buttons. */
export function InlineConfirm({ question, busy, onYes, onNo }: {
  question: string
  busy?: boolean
  onYes: () => void
  onNo: () => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { ref.current?.focus() }, [question])
  useEscapeLayer(onNo, !busy)
  return <div
    ref={ref} tabIndex={-1} role="group" aria-label={question}
    onKeyDown={(event) => {
      const isOnQuestion = event.target === event.currentTarget
      if (busy || !isOnQuestion) return
      if (event.key === "Enter") { event.preventDefault(); onYes() }
    }}
    className="flex items-center gap-1 py-0.5 text-[11px] text-ink-subtle outline-none"
  >
    <span className="min-w-0 flex-1">{question}</span>
    <button disabled={busy} onClick={onYes} className={ANSWER_CLASS}>Yes</button>
    <button disabled={busy} onClick={onNo} className={ANSWER_CLASS}>No</button>
  </div>
}
