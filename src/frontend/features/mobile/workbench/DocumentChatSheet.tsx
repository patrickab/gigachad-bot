// The chat of a workbench document as a bottom sheet over its view (`/m/document`): the file's thread as the desktop's
// workbench chat picks it (`useDocumentChat`, `openWorkbenchChat`), shown in `ThreadConversation`.
// - Nothing opens (no thread starts) before the sheet is first opened; afterwards it stays mounted while hidden, so
//   the draft and the live thread survive closing it
// - The first non-command prompt carries the file lead the desktop sends (`lib/workbenchLead`): owed without a user
//   message or after the file moved, then marked sent (`onLeadSent`, which informs a moved thread)
"use client"

import { useRef } from "react"
import { X } from "lucide-react"
import { useDocumentChat } from "@/hooks/useDocumentChat"
import { withLead } from "@/lib/workbenchLead"
import { cn } from "@/lib/utils"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ThreadConversation } from "../thread/ThreadConversation"

interface DocumentChatSheetProps {
  /** The chat's link key: the Markdown file, or the LaTeX project folder */
  chatKey: string
  /** The line naming the file or project to a thread in `cwd` (`fileLead`, `projectLead`) */
  namedLead: (cwd: string) => string
  isOpen: boolean
  /** Whether the sheet was ever opened: the chat's thread opens from then on */
  hasOpened: boolean
  onClose: () => void
}

export function DocumentChatSheet({ chatKey, namedLead, isOpen, hasOpened, onClose }: DocumentChatSheetProps) {
  const chat = useDocumentChat(chatKey, namedLead, undefined, hasOpened)
  // Whether the prompt being sent carries the lead: a command does not, and then the lead stays owed
  const isLeadInPrompt = useRef(false)

  const leadPrompt = (text: string) => {
    const ledText = withLead(text, chat.lead)
    isLeadInPrompt.current = ledText !== text
    return ledText
  }
  const markLeadSent = () => {
    if (isLeadInPrompt.current) chat.onLeadSent()
  }

  if (!hasOpened) return null
  return (
    <div className={cn("fixed inset-0 z-40 flex flex-col justify-end", !isOpen && "hidden")}>
      <div className="flex-1 bg-backdrop" onClick={onClose} aria-hidden="true" />
      <section
        aria-label="Chat"
        className="flex h-[80dvh] flex-col rounded-t-2xl border-t border-divider bg-surface pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)] shadow-[var(--shadow-lg)]"
      >
        <header className="flex shrink-0 items-center border-b border-divider pl-4 pr-1">
          <h2 className="min-w-0 flex-1 truncate text-sm font-medium">Chat</h2>
          <button type="button" aria-label="Close chat" onClick={onClose} className="flex h-11 w-11 items-center justify-center rounded-md text-ink-subtle active:bg-hover">
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </header>
        <div className="flex min-h-0 flex-1 flex-col">
          {chat.error && <ErrorText className="shrink-0 px-4 py-3">{chat.error}</ErrorText>}
          {!chat.error && !chat.opened && <LoadingPlaceholder />}
          {chat.opened && (
            <div className="min-h-0 flex-1">
              <ThreadConversation threadId={chat.opened.thread.threadId} beforeSend={leadPrompt} onSent={markLeadSent} />
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
