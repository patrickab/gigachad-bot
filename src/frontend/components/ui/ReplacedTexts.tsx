// Messages with the user's text that a file does not hold, to copy it from: another writer changed the same lines, or a save failed.
// They outlive the editor the text was typed in and stay until the user closes them.
"use client"

import { useState } from "react"
import { X } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useStore } from "@/hooks/useStore"
import { copyText } from "@/lib/copyText"
import { baseName } from "@/lib/paths"
import { createStore } from "@/lib/store"

type LossReason = "replaced" | "unsaved"

interface LostText { id: number; path: string; text: string; reason: LossReason }

const MESSAGES: Record<LossReason, (fileName: string) => string> = {
  replaced: (fileName) => `Your text in ${fileName} was replaced by a newer change`,
  unsaved: (fileName) => `Your last changes to ${fileName} could not be saved`,
}

const lostTexts = createStore<LostText[]>([])
let lastId = 0

/** Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone. */
export function offerLostText(path: string, text: string, reason: LossReason): void {
  lostTexts.set([...lostTexts.get(), { id: ++lastId, path, text, reason }])
}

/** The lines of `mine` from the first to the last one that differs from `theirs`. */
export function linesReplacedBy(theirs: string, mine: string): string {
  const [theirLines, myLines] = [theirs.split("\n"), mine.split("\n")]
  const shorter = Math.min(theirLines.length, myLines.length)
  let start = 0
  while (start < shorter && theirLines[start] === myLines[start]) start++
  let end = 0
  while (end < shorter - start && theirLines.at(-1 - end) === myLines.at(-1 - end)) end++
  return myLines.slice(start, myLines.length - end).join("\n")
}

/** Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed lines. */
export function offerReplacedText(path: string, mine: string, theirs: string): boolean {
  const text = linesReplacedBy(theirs, mine)
  if (text.trim() === "") return false
  offerLostText(path, text, "replaced")
  return true
}

const close = (id: number) => lostTexts.set(lostTexts.get().filter((lost) => lost.id !== id))

/** All open messages, rendered once for the whole app. */
export function ReplacedTexts() {
  const shown = useStore(lostTexts)
  if (shown.length === 0) return null
  return (
    <div className="fixed bottom-5 right-5 z-[100] flex max-h-[80dvh] w-80 max-w-[calc(100vw-2.5rem)] flex-col gap-2 overflow-y-auto">
      {shown.map((lost) => <LostTextMessage key={lost.id} lost={lost} />)}
    </div>
  )
}

function LostTextMessage({ lost: { id, path, text, reason } }: { lost: LostText }) {
  const [hasCopyFailed, setHasCopyFailed] = useState(false)
  const copy = () => copyText(text).then(() => close(id), () => setHasCopyFailed(true))
  const hasText = text.trim() !== ""
  return (
    <div role="status" className="shrink-0 rounded-lg border border-divider bg-surface-elevated p-3 text-sm text-ink shadow-lg">
      <div className="flex items-start gap-2">
        <span className="min-w-0 flex-1 break-words">{MESSAGES[reason](baseName(path))}</span>
        <IconButton icon={X} label="Close message" onClick={() => close(id)} className="-mr-1 -mt-1" />
      </div>
      {hasText && (
        <>
          <pre className="mt-2 max-h-40 select-text overflow-y-auto bg-transparent shadow-none! whitespace-pre-wrap break-words font-mono text-xs text-ink-muted">{text}</pre>
          <button type="button" onClick={() => void copy()} className="mt-2 font-medium text-ink hover:underline">{hasCopyFailed ? "Could not copy, select the text instead" : "Copy"}</button>
        </>
      )}
    </div>
  )
}
