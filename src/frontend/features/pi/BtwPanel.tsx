// The `/btw` side-question panel, drawn as a pinned tab of the tab's file panel (`PinnedPanel`, a portal).
// - Pure view: the threads come from `btw.ts` (a thread's side-question forks), `actions` act on them; the newest
//   thread is the current one, older ones are collapsed
// - The follow-up input is disabled while the current thread streams; Escape closes (dismisses) it
// - Used by `useThreadSideQuestion.tsx`
"use client"

import { useState } from "react"
import { MessageCircleQuestion, Square, X } from "lucide-react"
import { LaTeXMarkdown, type FileLinks } from "@/components/content/LaTeXMarkdown"
import { IconButton } from "@/components/ui/IconButton"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { PinnedPanel } from "@/features/editor/FilePanel"
import type { BtwThread } from "./btw"

/** The file panel's pinned tab after the brainstorm (0). */
const BTW_TAB_ORDER = 1

export interface BtwActions {
  followUp: (id: string, question: string) => void
  cancel: (id: string) => void
  dismiss: (id: string) => void
}

function Exchange({ question, answer, streaming, error, fileLinks }: { question: string; answer: string; streaming: boolean; error?: string; fileLinks?: FileLinks }) {
  return (
    <div className="flex flex-col gap-1">
      <div className="break-words text-ink-muted"><LaTeXMarkdown content={question} /></div>
      {answer && <LaTeXMarkdown content={answer} streaming={streaming} fileLinks={fileLinks} />}
      {error && <p role="status" className="text-danger">{error}</p>}
    </div>
  )
}

function FollowUpInput({ onSend, onClose, disabled }: { onSend: (question: string) => void; onClose: () => void; disabled: boolean }) {
  const [draft, setDraft] = useState("")
  return (
    <input
      aria-label="Follow-up"
      value={draft}
      disabled={disabled}
      placeholder="Follow up"
      onChange={(event) => setDraft(event.target.value)}
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing) return
        if (event.key === "Escape") {
          event.preventDefault()
          event.stopPropagation()
          onClose()
        } else if (event.key === "Enter" && !event.shiftKey && draft.trim()) {
          event.preventDefault()
          onSend(draft.trim())
          setDraft("")
        }
      }}
      className="w-full rounded-md bg-transparent px-1 py-1 text-ink outline-none placeholder:text-ink-faint focus-visible:outline-1 focus-visible:outline-ink-muted disabled:opacity-40"
    />
  )
}

/**
 * The `/btw` conversation as a tab of the tab's file panel, present while a thread exists.
 *
 * - Questions read back after a reload show it too, so whoever asks a new one uncovers the panel
 * - A new question shows the tab, its close dismisses the newest thread like the panel's own close
 */
export function BtwTab({ threads, actions, fileLinks }: { threads: BtwThread[]; actions: BtwActions; fileLinks?: FileLinks }) {
  const current = threads.at(-1)
  if (!current) return null
  return (
    <PinnedPanel id="btw" label="btw" icon={MessageCircleQuestion} order={BTW_TAB_ORDER} onClose={() => actions.dismiss(current.id)} revealKey={current.id}>
      <SidePanelScroll className="px-4 pb-3">
        <BtwPanel threads={threads} actions={actions} fileLinks={fileLinks} />
      </SidePanelScroll>
    </PinnedPanel>
  )
}

/**
 * The `/btw` side questions: the newest thread (question, streaming answer, follow-ups, a follow-up input,
 * Stop while it streams, close to dismiss it), older ones collapsed. Draws what `btw.ts` reads from a thread's
 * side-question forks; `actions` act on them.
 */
export function BtwPanel({ threads, actions, fileLinks }: { threads: BtwThread[]; actions: BtwActions; fileLinks?: FileLinks }) {
  if (threads.length === 0) return null
  const current = threads[threads.length - 1]
  const older = threads.slice(0, -1).reverse()
  const streaming = current.status === "streaming"
  const last = current.followUps.at(-1)
  return (
    <section aria-label="Side question" className="flex flex-col gap-2 text-sm">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <Exchange question={current.question} answer={current.answer} streaming={streaming && !last} error={!last && current.status === "error" ? current.error : undefined} fileLinks={fileLinks} />
        </div>
        {streaming && <IconButton icon={Square} label="Cancel side question" onClick={() => actions.cancel(current.id)} />}
        <IconButton icon={X} label="Close side question" onClick={() => actions.dismiss(current.id)} />
      </div>
      {current.followUps.map((followUp, index) => (
        <Exchange key={`${followUp.createdAt}-${index}`} question={followUp.question} answer={followUp.answer} streaming={followUp.status === "streaming"} error={followUp.status === "error" ? followUp.error : undefined} fileLinks={fileLinks} />
      ))}
      <FollowUpInput key={current.id} disabled={streaming} onSend={(question) => actions.followUp(current.id, question)} onClose={() => actions.dismiss(current.id)} />
      {older.length > 0 && (
        <details className="text-xs text-ink-subtle">
          <summary className="cursor-pointer select-none hover:text-ink">Earlier ({older.length})</summary>
          <ul className="mt-1 flex flex-col gap-1">
            {older.map((thread) => (
              <li key={thread.id}>
                <details>
                  <summary className="cursor-pointer truncate hover:text-ink">{thread.question}</summary>
                  <div className="mt-1 flex flex-col gap-2 text-sm">
                    <Exchange question={thread.question} answer={thread.answer} streaming={thread.status === "streaming" && thread.followUps.length === 0} fileLinks={fileLinks} />
                    {thread.followUps.map((followUp, index) => (
                      <Exchange key={index} question={followUp.question} answer={followUp.answer} streaming={followUp.status === "streaming"} error={followUp.error} fileLinks={fileLinks} />
                    ))}
                    <div className="flex justify-end">
                      <IconButton icon={X} label={`Close ${thread.question}`} onClick={() => actions.dismiss(thread.id)} />
                    </div>
                  </div>
                </details>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  )
}
