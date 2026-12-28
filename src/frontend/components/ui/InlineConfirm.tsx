// A yes/no question in one line, for a place where a dialog is too much. It takes the focus: Enter answers yes, Escape no.
"use client"

import { useEffect, useRef } from "react"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

const ANSWER_CLASS = "rounded px-1 text-ink-muted hover:bg-hover hover:text-ink disabled:opacity-50"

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
