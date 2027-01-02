// The chat panel of a workbench or viewed file: the file's thread below the model controls and the menu of its threads.
"use client"

import { useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { History, Plus, Trash2 } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { FilePanel } from "@/features/editor/FilePanel"
import { EnclosingDocument, useLeaveOnceSaved } from "@/features/editor/openDocuments"
import type { PiInsertion } from "@/features/pi/PiComposer"
import { PiPanelBar, ThreadComposerUsage, type PiCatalogProps, type PiPanelHeader } from "@/features/pi/PiTopBar"
import type { OutgoingText } from "@/hooks/useOutgoing"
import { ThreadView, type ThreadHeaderProps } from "@/features/pi/ThreadView"
import { OtherSessions } from "@/features/pi/OtherSessions"
import { useThreadWork } from "@/features/threads/useThreadWork"
import { useUnmergedConfirmation } from "@/features/pi/useUnmergedConfirmation"
import { archiveThread, fetchWorkbenchChats } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { cn, errorMessage } from "@/lib/utils"
import { withoutFileLead } from "@/lib/workbenchLead"
import type { DocumentChat as DocumentChatState } from "@/hooks/useDocumentChat"
import type { ShownThread } from "./WorkbenchChat"
import { EditorNote } from "./WorkbenchNotes"

const ICON_BUTTON = "rounded-md p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink"

function titleOf(thread: ThreadSummary): string {
  return withoutFileLead(thread.title ?? "").trim() || "New session"
}

/** The menu of the file's threads and of other sessions to go on with, and a New session button. Archiving the shown thread starts a new one. Another thread takes the place of `shownThreadId` once the editors in that are saved. */
export function SessionMenu({ chat, shownThreadId, onNew }: { chat: DocumentChatState; shownThreadId: string | undefined; onNew: () => void }) {
  const leaveOnceSaved = useLeaveOnceSaved(shownThreadId)
  const leave = (next: () => void) => shownThreadId === undefined ? next() : void leaveOnceSaved(next)
  const select = (threadId: string) => leave(() => chat.select(threadId))
  const [threads, setThreads] = useState<ThreadSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const activeId = chat.opened?.thread.threadId ?? null
  // Loaded on every opening: a new thread announces no list change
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
      if (threadId === activeId) leave(onNew)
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
        <div className="absolute right-0 top-full z-50 mt-1 flex max-h-[60vh] w-72 max-w-[80vw] flex-col overflow-y-auto rounded-2xl border border-divider/50 bg-surface p-1 text-xs shadow-[var(--shadow-lg)]">
        <ul className="flex flex-col">
          {threads === null && !error && <li className="px-2.5 py-1.5 text-ink-faint">Loading…</li>}
          {threads?.map((thread) => (
            <li key={thread.threadId} className="group flex items-center rounded-xl transition-colors hover:bg-hover">
              <button
                type="button"
                aria-current={thread.threadId === activeId ? "true" : undefined}
                onClick={() => { close(); select(thread.threadId) }}
                className={cn(
                  "min-w-0 flex-1 truncate rounded-xl px-2.5 py-1.5 text-left",
                  thread.threadId === activeId ? "text-ink" : "text-ink-subtle",
                )}
              >
                {titleOf(thread)}
              </button>
              <button
                type="button"
                aria-label={`Archive ${titleOf(thread)}`}
                onClick={() => void archive(thread, close)}
                className={cn(ICON_BUTTON, "mr-1 shrink-0 hidden-until-hover group-hover:opacity-100 focus-visible:opacity-100")}
              >
                <Trash2 aria-hidden className="h-3.5 w-3.5" />
              </button>
            </li>
          ))}
          {error && <li><ErrorText className="px-2.5 py-1">{error}</ErrorText></li>}
        </ul>
        {threads && <OtherSessions path={chat.path} linked={threads} onPick={(threadId) => { close(); select(threadId) }} />}
        </div>
      )}
    </MenuPopover>
    <button type="button" aria-label="New session" onClick={() => leave(onNew)} className={ICON_BUTTON}>
      <Plus aria-hidden className="h-3.5 w-3.5" />
    </button>
  </>
}

interface DocumentThreadProps {
  chat: DocumentChatState
  /** Shown in place of `chat`'s thread. */
  visited?: ShownThread | null
  modelProps: PiCatalogProps
  insertion?: PiInsertion | null
  onInserted?: () => void
  outgoing?: OutgoingText | null
}

/** The open thread of `chat`, null while it opens or may not be sent anything yet. */
export function threadOf({ opened, pending, lead, onLeadSent }: DocumentChatState): ShownThread | null {
  return opened && !pending ? { threadId: opened.thread.threadId, cwd: opened.thread.cwd, lead, onLeadSent } : null
}

type DocumentHeader = ThreadHeaderProps & Pick<PiPanelHeader, "factory">

type ShownThreadViewProps = Pick<DocumentThreadProps, "insertion" | "onInserted" | "outgoing"> & {
  thread: ShownThread
  renderHeader: (header: DocumentHeader) => ReactNode
}

/** A thread with its cost at the composer and its factory agents beside its subagents. */
function ShownThreadView({ thread, renderHeader, ...composer }: ShownThreadViewProps) {
  const { threadId, cwd, lead, onLeadSent } = thread
  const factory = useThreadWork(threadId)
  return (
    <EnclosingDocument path={threadId}><ThreadView
      threadId={threadId}
      cwd={cwd}
      renderHeader={(header) => renderHeader({ ...header, factory })}
      composerTrailing={() => <ThreadComposerUsage threadId={threadId} subCost={factory.cost} factory={factory} />}
      lead={lead}
      onLeadSent={onLeadSent}
      {...composer}
    /></EnclosingDocument>
  )
}

/** A file's thread, its controls drawn into `bar`. A new thread starts on the shown thread's model. */
function DocumentThread({ chat, visited, bar, modelProps, insertion, onInserted, outgoing }: DocumentThreadProps & { bar: HTMLElement | null }) {
  const { opened, error, pending } = chat
  const thread = visited ?? threadOf(chat)
  const inBar = (header: DocumentHeader | null) => bar && createPortal(
    <PiPanelBar header={header} modelProps={modelProps} actions={<SessionMenu chat={chat} shownThreadId={thread?.threadId} onNew={() => chat.reset(header?.summary?.model ?? null)} />} />,
    bar,
  )

  return <>
    {opened && error && <ErrorText className="px-4 pt-2">{error}</ErrorText>}
    {opened?.pdfText?.state === "failed" && <ErrorText className="px-4 pt-2">The PDF&apos;s text could not be extracted</ErrorText>}
    {thread ? (
      <ShownThreadView
        key={thread.threadId}
        thread={thread}
        renderHeader={inBar}
        insertion={insertion}
        onInserted={onInserted}
        outgoing={outgoing}
      />
    ) : <>
      {inBar(null)}
      <EditorNote role="status">
        {error && !opened ? <ErrorText>{error}</ErrorText> : pending ? "Extracting the PDF text…" : "Loading…"}
      </EditorNote>
    </>}
  </>
}

/** One file's chat in the tab's file panel. */
export function DocumentChat({ width, onClose, ...thread }: DocumentThreadProps & { width?: number; onClose: () => void }) {
  const [bar, setBar] = useState<HTMLDivElement | null>(null)
  return (
    <FilePanel label="Chat" bare onClose={onClose} width={width} actions={<div ref={setBar} className="flex min-w-0 flex-1" />}>
      <DocumentThread bar={bar} {...thread} />
    </FilePanel>
  )
}
