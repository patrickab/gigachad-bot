// The bar of the comments waiting for one recipient: how many, the list on a press, and Send where it is not a composer's.
"use client"

import { useState } from "react"
import { ChevronUp, X } from "lucide-react"
import { cn } from "@/lib/utils"
import { removeComment, useComments } from "./commentStore"
import type { PassageComment } from "./passage"

/** Asks the surface that shows a comment to bring it into view (`Passages`). */
export const REVEAL_COMMENT = "gigachad:reveal-comment"

const reveal = (comment: PassageComment) => window.dispatchEvent(new CustomEvent(REVEAL_COMMENT, { detail: comment.id }))

export function CommentTray({ recipient, onSend, isSending = false, className }: {
  recipient: string
  /** Absent above a composer, whose next message takes them along. */
  onSend?: () => void
  isSending?: boolean
  className?: string
}) {
  const comments = useComments(recipient)
  const [isOpen, setOpen] = useState(false)
  if (comments.length === 0) return null
  const changed = comments.filter(({ isChanged }) => isChanged).length
  return (
    <section aria-label="Comments" data-passage-ui className={cn("pointer-events-auto rounded-2xl border border-divider/50 bg-surface text-xs shadow-[var(--shadow-md)]", className)}>
      {isOpen && (
        <ul className="max-h-60 overflow-y-auto border-b border-divider/50 p-1">
          {comments.map((comment) => (
            <li key={comment.id} className="group flex items-start rounded-xl transition-colors hover:bg-hover">
              <button type="button" onClick={() => reveal(comment)} className="min-w-0 flex-1 rounded-xl px-2.5 py-1.5 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
                <span className="line-clamp-2 break-words text-ink">{comment.note}</span>
                <span className="block truncate text-ink-faint">{comment.isChanged && <span className="text-warning">text changed · </span>}{comment.text}</span>
              </button>
              <button type="button" aria-label={`Delete comment: ${comment.note}`} onClick={() => removeComment(recipient, comment.id)} className="m-1 rounded-md p-1 text-ink-subtle opacity-0 transition-opacity hover:text-ink focus-visible:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100">
                <X size={12} aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="flex items-center gap-1 p-1">
        <button type="button" aria-expanded={isOpen} onClick={() => setOpen(!isOpen)} className="flex min-w-0 flex-1 items-center gap-1.5 rounded-xl px-2.5 py-1 text-left text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
          <span>{comments.length} {comments.length === 1 ? "comment" : "comments"}</span>
          {changed > 0 && <span className="text-warning">{changed} changed</span>}
          <ChevronUp size={12} aria-hidden="true" className={cn("transition-transform", isOpen && "rotate-180")} />
        </button>
        {onSend && <button type="button" disabled={isSending} onClick={onSend} className="rounded-xl bg-hover px-3 py-1 text-ink transition-colors hover:bg-active focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-40">{isSending ? "Sending…" : "Send"}</button>}
      </div>
    </section>
  )
}
