// The workbench of one Markdown file: its chat in the tab and the file as a tab of the right panel, edited there without Neovim.
"use client"

import { useEffect, useState } from "react"
import { FileText } from "lucide-react"
import { useComments } from "@/components/content/passages/commentStore"
import { CommentTray } from "@/components/content/passages/CommentTray"
import { Passages, type ReadPassage } from "@/components/content/passages/Passages"
import { sourcePlaceOf } from "@/components/content/passages/sourceLines"
import { useSendComments } from "@/components/content/passages/useSendComments"
import { selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"
import { useDetachDrag } from "@/components/ui/snap-view/detachDrag"
import { floatOwnView, type SnapRect } from "@/components/ui/snap-view/openViews"
import { OwnSnapContent, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { useTabActive, useTabId } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { PinnedPanel, usePanelTabShown, usePanelView, useRevealPanelTab } from "@/features/editor/FilePanel"
import { MarkdownEditor, type MarkdownPageView } from "@/features/editor/MarkdownEditor"
import { forkOf, ThreadAsk } from "@/features/pi/ThreadAsk"
import { useEventListener } from "@/hooks/useEventListener"
import { baseName, dirName } from "@/lib/paths"
import { fileLead } from "@/lib/workbenchLead"
import { isAltOnly } from "@/lib/utils"
import { useWorkbenchSnap, workbenchView } from "./snapWorkbenchView"
import { useWorkbenchChat, WorkbenchChat, type WorkbenchChatProps, type WorkbenchChatState } from "./WorkbenchChat"

const DOCUMENT_TAB = "document"

// Lets the last lines scroll clear of the comments' bar
const TRAY_ROOM_PX = 72

const alreadyMounted = () => {}

interface MarkdownWorkbenchProps extends WorkbenchChatProps {
  /** Absolute disk path of the file. */
  path: string
  /** The project the file belongs to, whose saved visuals can be inserted. */
  projectSlug: string | null
  /** A clicked `#file:<path>` link in the page. */
  onNavigate: (path: string) => void
}

/** The comments on the page's passages and the bar that sends them to the file's chat. */
function PageComments({ path, chat, isShown, page, text, settle }: MarkdownPageView & { path: string; chat: WorkbenchChatState; isShown: boolean }) {
  const [error, setError] = useState<string | null>(null)
  const recipient = `document:${path}`
  const { isSending, send } = useSendComments(recipient, {
    // The comments count in lines of the stored file
    prepare: async () => { if (!await settle()) throw new Error("the last edit could not be saved") },
    submit: chat.submit,
    onError: setError,
  })
  const placeOf = (range: Range) => {
    const markdown = page.querySelector<HTMLElement>("[data-markdown-root]")
    return markdown && sourcePlaceOf(markdown, text, range)
  }
  const linesAt = (range: Range) => {
    const place = placeOf(range)
    return place && { start: place.start, end: place.end }
  }
  const read = (range: Range): ReadPassage | null => {
    const place = placeOf(range)
    const selection = window.getSelection()
    const passage = place ? text.slice(place.from, place.to) : selection && selectionToMarkdown(selection, page)
    return passage ? { text: passage, lines: linesAt(range), document: { key: path, name: path, isReadable: true } } : null
  }
  return <>
    <Passages
      root={page}
      recipient={recipient}
      documentKey={path}
      read={read}
      linesAt={linesAt}
      isShown={isShown}
      renderAsk={(ask) => <ThreadAsk {...ask} open={forkOf(chat.threadId)} />}
    />
    <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex flex-col items-center gap-1 px-3">
      {error && <p role="alert" className="text-[11px] text-danger">{error}</p>}
      <CommentTray recipient={recipient} onSend={send} isSending={isSending} className="w-full max-w-sm" />
    </div>
  </>
}

export function MarkdownWorkbench({ path, projectSlug, onNavigate, ...chatProps }: MarkdownWorkbenchProps) {
  useTabWorkingDirectory(dirName(path))
  const chat = useWorkbenchChat(path, (cwd) => fileLead(path, cwd), chatProps)
  const { id, isFramed } = useWorkbenchSnap()
  const tabId = useTabId()
  const isInFront = usePanelTabShown(DOCUMENT_TAB)
  const hasComments = useComments(`document:${path}`).length > 0
  const float = (rect?: SnapRect) => tabId === null ? null : floatOwnView(workbenchView.kind, tabId, { path, projectSlug }, rect)
  const drag = useDetachDrag({ subject: path }, async (rect) => float(rect))

  const document = usePanelView(DOCUMENT_TAB, alreadyMounted)
  // The user opened the file, so it may take the room it needs
  const reveal = useRevealPanelTab()
  useEffect(() => { if (!isFramed) reveal(DOCUMENT_TAB, "user") }, [isFramed, reveal])
  useEventListener("window", "keydown", (event) => {
    if (!isAltOnly(event) || event.key !== "2") return
    event.preventDefault()
    document.toggle()
  }, { active: useTabActive() && !isFramed })

  return (
    <div className="flex h-full">
      <WorkbenchChat state={chat} place="center" modelProps={chatProps.modelProps} />
      <OwnSnapContent id={id} isInFrame={isFramed}>
        <MarkdownEditor
          path={path}
          projectSlug={projectSlug}
          onNavigate={onNavigate}
          bottomPadding={hasComments ? TRAY_ROOM_PX : 0}
          renderOver={(view) => <PageComments path={path} chat={chat} isShown={isFramed || isInFront} {...view} />}
        />
      </OwnSnapContent>
      {!isFramed && (
        <PinnedPanel id={DOCUMENT_TAB} label={baseName(path)} icon={FileText} place="view" detach={{ label: "Float document", onClick: () => float(), onPress: drag }}>
          <SnapSlot id={id} />
        </PinnedPanel>
      )}
    </div>
  )
}
