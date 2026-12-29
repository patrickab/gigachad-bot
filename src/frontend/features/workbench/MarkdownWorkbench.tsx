// The workbench of one Markdown file: Neovim, its rendered preview, which can be edited, and the chat.
"use client"

import { useCallback, useState } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { useComments } from "@/components/content/passages/commentStore"
import { CommentTray } from "@/components/content/passages/CommentTray"
import { Passages, type ReadPassage } from "@/components/content/passages/Passages"
import type { LineRange } from "@/components/content/passages/passage"
import { rowAndColumn, sourcePlaceOf, type SourcePlace } from "@/components/content/passages/sourceLines"
import { useSendComments } from "@/components/content/passages/useSendComments"
import { selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"
import { PictureHost } from "@/components/diagram/PictureHost"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { followFileLink, isToolArtifact } from "@/features/editor/useEditorView"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { usePreviewEdits } from "@/features/editor/usePreviewEdits"
import { writeRootFile } from "@/lib/client"
import { dirName } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { InsertIntoDocument } from "./InsertIntoDocument"
import { FRAMED_PAGE, PREVIEW_PAGE } from "@/components/ui/pages"
import { useWorkbenchNotice, type ReportNotice } from "./useWorkbenchNotice"
import { Workbench, type WorkbenchPane, type WorkbenchProps } from "./Workbench"
import { EditorNote } from "./WorkbenchFrame"

interface MarkdownWorkbenchProps extends Omit<WorkbenchProps, "renderPane" | "status" | "project" | "notices" | "onSaved" | "quoteLanguage"> {
  /** The project the file belongs to, which may give it a display name. */
  projectSlug: string | null
  /** A clicked `#file:<path>` link in the preview. */
  onNavigate: (path: string) => void
}

const linesIn = (place: SourcePlace | null): LineRange | null => place && { start: place.start, end: place.end }

// Lets the last lines scroll clear of the comments' bar
const TRAY_ROOM_PX = 56

/** The rendered Markdown, lined up with the editor. */
function MarkdownPage({ path, layout, text, unsaved, editUnsaved, loadError, refresh, onNavigate, onNotice, showPassage, saveUnsaved, comments }: WorkbenchPane & {
  path: string
  onNavigate: (path: string) => void
  onNotice: ReportNotice
}) {
  const { shownText, edit, settled } = usePreviewEdits({
    text,
    unsaved,
    editUnsaved,
    write: useCallback((next, base) => writeRootFile(path, next, base), [path]),
    refresh: useCallback(() => refresh(path), [path, refresh]),
    report: useCallback((notice) => onNotice("preview", notice), [onNotice]),
  })
  // An edit still on its way to Neovim would miss the workbench's own save. A refused one is reported already
  useSavesOnMove(path, async () => {
    if (!await settled()) return false
    return saveUnsaved().then(() => true, (cause: unknown) => {
      onNotice("preview", errorMessage(cause, "The edit was not saved, so the document stays open"))
      return false
    })
  })
  const hasComments = useComments(comments.recipient).length > 0
  const [page, setPage] = useState<HTMLElement | null>(null)
  const { isSending, send } = useSendComments(comments.recipient, {
    prepare: saveUnsaved,
    submit: comments.submit,
    onError: (message) => onNotice("comments", message),
  })
  const placeOf = (range: Range) => {
    const markdown = page?.querySelector<HTMLElement>("[data-markdown-root]")
    return markdown && shownText !== null ? sourcePlaceOf(markdown, shownText, range) : null
  }
  const read = (range: Range): ReadPassage | null => {
    const place = placeOf(range)
    const selection = window.getSelection()
    const text = place && shownText !== null ? shownText.slice(place.from, place.to) : selection && page && selectionToMarkdown(selection, page)
    return text ? { text, lines: linesIn(place), document: { key: path, name: path, isReadable: true } } : null
  }
  const point = (range: Range | null) => {
    const place = range && placeOf(range)
    showPassage(place && shownText !== null ? { first: rowAndColumn(shownText, place.from), last: rowAndColumn(shownText, place.to) } : null)
  }
  if (loadError) return <EditorNote className="h-full">{loadError}</EditorNote>
  if (shownText === null) return <LoadingPlaceholder size="fill" />
  const artifact = isToolArtifact(path, shownText)
  return (
    <div className="relative h-full">
    <div className="h-full overflow-y-auto" onClick={(event) => followFileLink(event, onNavigate)}>
      <div style={{ paddingTop: layout.top, paddingBottom: layout.bottom + (hasComments ? TRAY_ROOM_PX : 0) }}>
        <PictureHost
          ref={setPage}
          isFilled={artifact}
          className={cn("mx-auto", PREVIEW_PAGE, layout.isFramed && FRAMED_PAGE)}
          style={{ width: layout.width, minHeight: layout.height, height: artifact ? layout.height : undefined }}
        >
          {artifact ? <LaTeXMarkdown content={shownText} /> : <LaTeXMarkdown outline content={shownText} imageDirectory={dirName(path)} onContentChange={edit} savesWhileTyping />}
        </PictureHost>
      </div>
    </div>
    {page && !artifact && (
      <Passages
        root={page}
        recipient={comments.recipient}
        documentKey={path}
        read={read}
        linesAt={(range) => linesIn(placeOf(range))}
        onPoint={point}
        renderAsk={comments.renderAsk}
      />
    )}
    <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center px-3">
      <CommentTray recipient={comments.recipient} onSend={send} isSending={isSending} className="w-full max-w-sm" />
    </div>
    </div>
  )
}

export function MarkdownWorkbench({ projectSlug, onNavigate, ...props }: MarkdownWorkbenchProps) {
  const notices = useWorkbenchNotice()
  return (
    <Workbench
      {...props}
      // Keyed by path: an edit not yet answered belongs to the file it was made in
      renderPane={(pane) => <MarkdownPage key={props.path} path={props.path} onNavigate={onNavigate} onNotice={notices.report} {...pane} />}
      notices={notices}
      quoteLanguage="markdown"
      editorActions={(editor) => <InsertIntoDocument path={props.path} projectSlug={projectSlug} editor={editor} onNotice={notices.report} />}
    />
  )
}
