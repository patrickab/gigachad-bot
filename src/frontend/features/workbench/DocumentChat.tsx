// The chat panel of a workbench file or viewed file: the docked `ThreadView` of the file's thread below a header holding the model
// controls (`PiPanelBar`), the menu of the file's threads and New session. Data comes from `useDocumentChat`.
// - Thread ids are what the menu lists, selects and archives (`POST /api/threads/{id}/archive`)
// - A new thread starts on the shown thread's model (`header.summary.model`), on the role's defaults before it is read
"use client"

import { useState } from "react"
import { createPortal } from "react-dom"
import { History, Plus, Trash2 } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { FilePanel } from "@/features/editor/FilePanel"
import type { PiInsertion } from "@/features/pi/PiComposer"
import { PiPanelBar, type PiCatalogProps } from "@/features/pi/PiTopBar"
import type { OutgoingText } from "@/hooks/useOutgoing"
import { ThreadView, type ThreadHeaderProps } from "@/features/pi/ThreadView"
import { useUnmergedConfirmation } from "@/features/pi/useUnmergedConfirmation"
import { archiveThread, fetchWorkbenchChats } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { cn, errorMessage } from "@/lib/utils"
import { withoutFileLead } from "@/lib/workbenchLead"
import type { DocumentChat as DocumentChatState } from "@/hooks/useDocumentChat"

const CENTERED_NOTE = "flex flex-1 items-center justify-center text-xs text-ink-faint"
const ICON_BUTTON = "rounded-md p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** A thread's title in the menu, without the lead that named the file. */
function titleOf(thread: ThreadSummary): string {
  return withoutFileLead(thread.title ?? "").trim() || "New session"
}

/**
 * The file's threads and a button starting a new one, for the chat panel's header.
 *
 * - The list loads each time the menu opens (a new thread announces no list change): the file's linked threads, newest first
 * - The trash button archives a thread, archiving the shown one starts a new thread
 */
export function SessionMenu({ chat, onNew }: { chat: DocumentChatState; onNew: () => void }) {
  const [threads, setThreads] = useState<ThreadSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const activeId = chat.opened?.thread.threadId ?? null
  const load = () => {
    fetchWorkbenchChats(chat.path).then(
      (listed) => {
        setThreads([...listed.threads].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)))
        setError(null)
      },
      (cause: unknown) => setError(errorMessage(cause, "Could not list the sessions of this file")),
    )
  }
  const { confirmRemoval, dialog } = useUnmergedConfirmation()
  /** The menu lies in the browser's top layer, above every dialog: it closes before the question shows. */
  const archive = async (thread: ThreadSummary, closeMenu: () => void) => {
    const { threadId } = thread
    try {
      if (!await confirmRemoval(threadId, titleOf(thread), "archive", closeMenu)) return
      await archiveThread(threadId, true)
      setThreads((listed) => listed?.filter((thread) => thread.threadId !== threadId) ?? null)
      if (threadId === activeId) onNew()
    } catch (cause) {
      setError(errorMessage(cause, "Could not archive the session"))
    }
  }

  return <>
    {dialog}
    <MenuPopover
      className="relative"
      trigger={(open, toggle) => (
        <button
          type="button"
          aria-label="Sessions of this file"
          aria-expanded={open}
          onClick={() => {
            if (!open) load()
            toggle()
          }}
          className={ICON_BUTTON}
        >
          <History aria-hidden className="h-3.5 w-3.5" />
        </button>
      )}
    >
      {(open, close) => open && (
        <ul className="absolute right-0 top-full z-50 mt-1 flex max-h-[60vh] w-72 max-w-[80vw] flex-col overflow-y-auto rounded-2xl border border-divider/50 bg-surface p-1 text-xs shadow-[var(--shadow-lg)]">
          {threads === null && !error && <li className="px-2.5 py-1.5 text-ink-faint">Loading…</li>}
          {threads?.map((thread) => (
            <li key={thread.threadId} className="group flex items-center rounded-xl transition-colors hover:bg-hover">
              <button
                type="button"
                aria-current={thread.threadId === activeId ? "true" : undefined}
                onClick={() => { close(); chat.select(thread.threadId) }}
                className={cn(
                  "min-w-0 flex-1 truncate rounded-xl px-2.5 py-1.5 text-left focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted",
                  thread.threadId === activeId ? "text-ink" : "text-ink-subtle",
                )}
              >
                {titleOf(thread)}
              </button>
              <button
                type="button"
                aria-label={`Archive ${titleOf(thread)}`}
                onClick={() => void archive(thread, close)}
                className={cn(ICON_BUTTON, "mr-1 shrink-0 opacity-0 group-hover:opacity-100 focus-visible:opacity-100")}
              >
                <Trash2 aria-hidden className="h-3.5 w-3.5" />
              </button>
            </li>
          ))}
          {error && <ErrorText className="px-2.5 py-1">{error}</ErrorText>}
        </ul>
      )}
    </MenuPopover>
    <button type="button" aria-label="New session" onClick={onNew} className={ICON_BUTTON}>
      <Plus aria-hidden className="h-3.5 w-3.5" />
    </button>
  </>
}

/**
 * One file's chat (`useDocumentChat`) in the tab's file panel: the docked `ThreadView` below a compact header.
 *
 * - The header (`PiPanelBar` in the panel's top row) shows the thread's live dot, harness, thinking, model (the chats' dropdown over `modelProps`)
 *   and context readout, then the file's threads and New session
 * - A new thread starts on the shown thread's model and thinking level
 * - `insertion` (a quote, a canvas screenshot) goes into the composer once the thread is ready
 * - A PDF whose text is still extracted shows that instead of the thread until it is ready (`pending`); one whose extraction failed says so above the thread
 */
export function DocumentChat({ chat, width, onClose, modelProps, insertion, onInserted, outgoing }: {
  chat: DocumentChatState
  width: number
  onClose: () => void
  modelProps: PiCatalogProps
  insertion?: PiInsertion | null
  onInserted?: () => void
  outgoing?: OutgoingText | null
}) {
  const [bar, setBar] = useState<HTMLDivElement | null>(null)
  const { opened, error, pending } = chat
  const inBar = (header: ThreadHeaderProps | null) => bar && createPortal(
    <PiPanelBar header={header} modelProps={modelProps} actions={<SessionMenu chat={chat} onNew={() => chat.reset(header?.summary?.model ?? null)} />} />,
    bar,
  )

  return (
    <FilePanel label="Chat" bare onClose={onClose} width={width} actions={<div ref={setBar} className="flex min-w-0 flex-1" />}>
      {opened && error && <ErrorText className="px-4 pt-2">{error}</ErrorText>}
      {opened?.pdfText?.state === "failed" && <ErrorText className="px-4 pt-2">The PDF&apos;s text could not be extracted</ErrorText>}
      {opened && !pending ? (
        <ThreadView
          key={opened.thread.threadId}
          threadId={opened.thread.threadId}
          cwd={opened.thread.cwd}
          renderHeader={inBar}
          insertion={insertion}
          onInserted={onInserted}
          outgoing={outgoing}
          lead={chat.lead}
          onLeadSent={chat.onLeadSent}
        />
      ) : <>
        {inBar(null)}
        <div role="status" className={CENTERED_NOTE}>
          {error && !opened ? <ErrorText>{error}</ErrorText> : pending ? "Extracting the PDF text…" : "Loading…"}
        </div>
      </>}
    </FilePanel>
  )
}
