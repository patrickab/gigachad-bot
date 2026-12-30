// Messages with the user's text that another writer's change to the same lines replaced, to copy it from.
// They outlive the editor the text was typed in and stay until the user closes them.
"use client"

import { useState } from "react"
import { X } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useStore } from "@/hooks/useStore"
import { copyText } from "@/lib/copyText"
import { baseName } from "@/lib/paths"
import { createStore } from "@/lib/store"

interface ReplacedText { id: number; path: string; text: string }

const replacedTexts = createStore<ReplacedText[]>([])
let lastId = 0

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
  replacedTexts.set([...replacedTexts.get(), { id: ++lastId, path, text }])
  return true
}

const close = (id: number) => replacedTexts.set(replacedTexts.get().filter((replaced) => replaced.id !== id))

/** All open messages, rendered once for the whole app. */
export function ReplacedTexts() {
  const shown = useStore(replacedTexts)
  if (shown.length === 0) return null
  return (
    <div className="fixed bottom-5 right-5 z-[100] flex max-h-[80dvh] w-80 max-w-[calc(100vw-2.5rem)] flex-col gap-2 overflow-y-auto">
      {shown.map((replaced) => <ReplacedTextMessage key={replaced.id} replaced={replaced} />)}
    </div>
  )
}

function ReplacedTextMessage({ replaced: { id, path, text } }: { replaced: ReplacedText }) {
  const [hasCopyFailed, setHasCopyFailed] = useState(false)
  const copy = () => copyText(text).then(() => close(id), () => setHasCopyFailed(true))
  return (
    <div role="status" className="shrink-0 rounded-lg border border-divider bg-surface-elevated p-3 text-sm text-ink shadow-lg">
      <div className="flex items-start gap-2">
        <span className="min-w-0 flex-1 break-words">Your text in {baseName(path)} was replaced by a newer change</span>
        <IconButton icon={X} label="Close message" onClick={() => close(id)} className="-mr-1 -mt-1" />
      </div>
      <pre className="mt-2 max-h-40 select-text overflow-y-auto bg-transparent shadow-none! whitespace-pre-wrap break-words font-mono text-xs text-ink-muted">{text}</pre>
      <button type="button" onClick={() => void copy()} className="mt-2 font-medium text-ink hover:underline">{hasCopyFailed ? "Could not copy, select the text instead" : "Copy"}</button>
    </div>
  )
}
