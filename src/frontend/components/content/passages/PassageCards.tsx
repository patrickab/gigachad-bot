// The cards at a passage: a note being written or changed, and a question with its answer streaming in.
"use client"

import { useEffect, useRef, useState, type KeyboardEvent } from "react"
import { Square, Trash2 } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { SelectionCard } from "@/components/ui/SelectionCard"

const FIELD = "max-h-60 min-h-0 w-full resize-none bg-transparent px-3 py-2 text-sm leading-6 text-ink outline-none [field-sizing:content] disabled:opacity-50"

const isEnter = (event: KeyboardEvent) => event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing

interface CardProps {
  bounds: DOMRect
  quote: string
  /** Its tab is in the background: the card stays with what was typed. */
  isHidden: boolean
  onClose: () => void
}

/** Enter keeps the note, and so does a press beside it: what was typed is never dropped. Escape leaves it as it was. */
export function NoteCard({ note = "", onSave, onRemove, onClose, ...card }: CardProps & { note?: string; onSave: (note: string) => void; onRemove?: () => void }) {
  const [text, setText] = useState(note)
  const save = () => {
    const next = text.trim()
    if (next && next !== note) onSave(next)
    onClose()
  }
  return (
    <SelectionCard {...card} label="Comment on selection" onClose={onClose} onPressOutside={save}>
      <div className="flex items-end">
        <textarea
          autoFocus
          aria-label="Comment"
          rows={2}
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => { if (isEnter(event)) { event.preventDefault(); save() } }}
          className={FIELD}
        />
        {onRemove && <div className="p-1.5"><IconButton icon={Trash2} label="Delete comment" onClick={() => { onRemove(); onClose() }} /></div>}
      </div>
    </SelectionCard>
  )
}

/** A question's answer, as whoever answers it reports it. */
export interface PassageAnswer {
  answer: string
  isStreaming: boolean
  error: string | null
  /** Answers false when the question was not taken: it goes back into the field. */
  ask: (question: string) => boolean | Promise<boolean>
  stop: () => void
}

/** Asks and shows the answer in place; another question may follow, the card stays until it is closed. */
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer }) {
  const [question, setQuestion] = useState("")
  const [asked, setAsked] = useState("")
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => { end.current?.scrollIntoView?.({ block: "nearest" }) }, [answer])
  const send = async () => {
    const text = question.trim()
    if (!text || isStreaming) return
    setAsked(text)
    setQuestion("")
    if (await ask(text)) return
    setAsked(asked)
    setQuestion((typed) => typed || text)
  }
  return (
    <SelectionCard {...card} label="Ask about selection" onClose={onClose} onPressOutside={() => { if (!asked && !question.trim()) onClose() }}>
      {asked && (
        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2 text-sm">
          <p className="mb-1 break-words text-xs text-ink-muted">{asked}</p>
          {answer ? <LaTeXMarkdown compact content={answer} streaming={isStreaming} /> : isStreaming && <p role="status" className="text-xs text-ink-faint">Thinking…</p>}
          <div ref={end} />
        </div>
      )}
      <ErrorText className="px-3 pb-1">{error}</ErrorText>
      <div className="flex shrink-0 items-end border-t border-divider/50">
        <textarea
          autoFocus
          aria-label="Question"
          rows={1}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => { if (isEnter(event)) { event.preventDefault(); void send() } }}
          className={FIELD}
        />
        {isStreaming && <div className="p-1.5"><IconButton icon={Square} label="Stop answer" onClick={stop} /></div>}
      </div>
    </SelectionCard>
  )
}
