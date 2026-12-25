// The decisions agents wait for (contract decision-asks-api), above the phone's sessions: each question opens a sheet with its
// background and options; an own answer can be typed instead.
// - Read on mount, on every return to the foreground and at `POLL_MS` while the page is visible: asks are not pushed
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { CircleHelp } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { usePageVisible } from "@/hooks/usePolling"
import { answerAsk, listOpenAsks, onForeground } from "@/lib/client"
import type { Ask, AskAnswerChoice } from "@/lib/domain/decisions"
import { describeError } from "@/lib/utils"
import { BottomSheet, FIELD, PRIMARY_BUTTON, SectionHeading, SheetRow } from "../ui"

const POLL_MS = 20_000

function useOpenAsks(): { asks: Ask[]; drop: (id: string) => void } {
  const [asks, setAsks] = useState<Ask[]>([])
  const isVisible = usePageVisible()
  // A read begun before an answer was accepted still lists that question
  const answered = useRef(new Set<string>())
  // A failed read keeps what is shown; the next one follows shortly
  const read = useCallback(() => { listOpenAsks().then((open) => setAsks(open.filter((ask) => !answered.current.has(ask.id))), () => {}) }, [])
  const drop = (id: string) => {
    answered.current.add(id)
    setAsks((current) => current.filter((ask) => ask.id !== id))
  }
  useEffect(() => onForeground(read), [read])
  useEffect(() => {
    if (!isVisible) return
    read()
    const timer = window.setInterval(read, POLL_MS)
    return () => window.clearInterval(timer)
  }, [isVisible, read])
  return { asks, drop }
}

export function OpenAsks() {
  const { asks, drop } = useOpenAsks()
  const [openId, setOpenId] = useState<string | null>(null)
  const open = asks.find((ask) => ask.id === openId)
  if (asks.length === 0) return null
  return <section aria-label="Decisions">
    <SectionHeading count={asks.length}>Decisions</SectionHeading>
    {asks.map((ask) => (
      <button key={ask.id} type="button" onClick={() => setOpenId(ask.id)} className="mx-3 mb-2 flex min-h-14 w-[calc(100%-1.5rem)] items-center gap-3 rounded-2xl border border-divider bg-surface px-4 py-3 text-left active:bg-hover">
        <CircleHelp className="h-5 w-5 shrink-0 text-ink-subtle" aria-hidden="true" />
        <span className="line-clamp-3 text-sm text-ink">{ask.question}</span>
      </button>
    ))}
    {open && <AskSheet key={open.id} ask={open} onClose={() => setOpenId(null)} onAnswered={() => { setOpenId(null); drop(open.id) }} />}
  </section>
}

function AskSheet({ ask, onClose, onAnswered }: { ask: Ask; onClose: () => void; onAnswered: () => void }) {
  const [text, setText] = useState("")
  const [isSending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const answer = async (choice: AskAnswerChoice) => {
    setSending(true)
    setError(null)
    try {
      await answerAsk(ask.id, choice)
      onAnswered()
    } catch (reason) {
      setError(describeError(reason))
      setSending(false)
    }
  }
  return (
    <BottomSheet title="Decision" isOpen onClose={onClose}>
      <div className="flex flex-col gap-3 px-3 pb-3">
        <p className="text-base text-ink">{ask.question}</p>
        {ask.problem && <p className="whitespace-pre-wrap text-sm text-ink-muted">{ask.problem}</p>}
        {ask.implications && <p className="whitespace-pre-wrap text-sm text-ink-subtle">{ask.implications}</p>}
        <ErrorText>{error}</ErrorText>
      </div>
      {ask.options.map((option, index) => (
        <SheetRow key={index} label={option.label} detail={option.recommended ? "Recommended" : undefined} selected={option.recommended} disabled={isSending} onClick={() => void answer({ option: index })} />
      ))}
      <form className="flex items-end gap-2 px-2 pt-2" onSubmit={(event) => { event.preventDefault(); if (text.trim()) void answer({ text: text.trim() }) }}>
        <textarea aria-label="Own answer" placeholder="Own answer" rows={1} value={text} onChange={(event) => setText(event.target.value)} className={`${FIELD} field-sizing-content max-h-40 resize-none`} />
        <button type="submit" disabled={isSending || !text.trim()} className={PRIMARY_BUTTON}>Send</button>
      </form>
    </BottomSheet>
  )
}
