// Comments and questions on the built PDF of a LaTeX project: they go to the project's chat, named by the source lines SyncTeX finds.
// - SyncTeX knows lines, not words, and answers after the comment was made; one it finds nothing for keeps its page and full quote
// - The commented source lines are remembered as text and found again in the saved file when sending: edits above move them,
//   an edited passage counts as changed. The rebuilt PDF is not asked, it may lag behind the file
// - Pointing at a comment marks its source lines in Neovim, when they lie in the file that is open there
"use client"

import { useRef, useState, type ReactNode } from "react"
import { commentsFor, updateComment } from "@/components/content/passages/commentStore"
import { anchorOfLines, holdsWordsOf, linesOf, locate } from "@/components/content/passages/passage"
import { CommentTray } from "@/components/content/passages/CommentTray"
import { Passages } from "@/components/content/passages/Passages"
import { useSendComments } from "@/components/content/passages/useSendComments"
import { PDF_SCOPES, pdfSpotsOf, readPdfPassage } from "@/components/content/pdf/pdfPassages"
import type { WorkbenchComments, WorkbenchPane } from "@/features/workbench/Workbench"
import type { ReportNotice } from "@/features/workbench/useWorkbenchNotice"
import { findSynctexSource, loadFileViewerText } from "@/lib/client"

/** The source file and lines behind `range`, null when SyncTeX knows none or its ends lie in two files. */
async function sourceOf(root: string, range: Range) {
  const spots = pdfSpotsOf(range)
  if (spots.length === 0) return null
  const [first, last] = await Promise.all(spots.map(({ page, x, y, word }) => findSynctexSource(root, page, x, y, word)))
  if (!first || !last || first.path !== last.path) return null
  return { path: first.path, lines: { start: Math.min(first.line, last.line), end: Math.max(first.line, last.line) } }
}

/** Works out the source lines of every comment again, in the files as they are saved now. */
async function followSources(recipient: string) {
  const comments = commentsFor(recipient).filter(({ source }) => source !== undefined)
  const paths = [...new Set(comments.map(({ document }) => document.key))]
  // A file that cannot be read shows no lines any more: its comments go out with their full quote
  const texts = new Map(await Promise.all(paths.map(async (path) => [path, await loadFileViewerText(path).catch(() => null)] as const)))
  for (const { id, document, source } of comments) {
    const text = texts.get(document.key) ?? null
    const at = text === null || !source ? null : locate(text, source)
    updateComment(recipient, id, text === null || !source || at === null ? { isChanged: true } : { isChanged: false, lines: linesOf(text, at, at + source.quote.length) })
  }
}

export function LatexComments({ root, path, showPassage, comments, saveUnsaved, onNotice, children }: {
  root: string | null
  /** The file open in Neovim. */
  path: string
  showPassage: WorkbenchPane["showPassage"]
  comments: WorkbenchComments
  saveUnsaved: () => Promise<void>
  onNotice: ReportNotice
  children: ReactNode
}) {
  const { recipient, submit, renderAsk } = comments
  const [pages, setPages] = useState<HTMLElement | null>(null)
  const { isSending, send } = useSendComments(recipient, { prepare: async () => { await saveUnsaved(); await followSources(recipient) }, submit, onError: (message) => onNotice("comments", message) })
  const nameSource = (id: string, range: Range) => {
    if (root === null) return
    sourceOf(root, range).then(async (source) => {
      if (!source) return
      const anchor = anchorOfLines(await loadFileViewerText(source.path), source.lines)
      // The PDF may be older than the file, its lines then hold other text: the comment keeps its page and full quote
      const comment = commentsFor(recipient).find((entry) => entry.id === id)
      if (anchor && comment && holdsWordsOf(anchor.quote, comment.text)) updateComment(recipient, id, { lines: source.lines, source: anchor, document: { key: source.path, name: source.path, isReadable: true } })
    }).catch(() => {})
  }
  const lastPointed = useRef<Range | null>(null)
  const point = (range: Range | null) => {
    lastPointed.current = range
    if (range === null || root === null) return showPassage(null)
    sourceOf(root, range).then((source) => {
      if (lastPointed.current !== range) return
      showPassage(source?.path === path ? { first: [source.lines.start - 1, 0], last: [source.lines.end, 0] } : null)
    }).catch(() => {})
  }
  return (
    <div className="relative h-full">
      <div ref={setPages} className="h-full">{children}</div>
      {pages && root !== null && (
        <Passages
          root={pages}
          recipient={recipient}
          scopes={PDF_SCOPES}
          read={(range) => readPdfPassage(range, { key: root, name: `the PDF built from ${root}`, isReadable: false })}
          onAdded={nameSource}
          onPoint={point}
          renderAsk={renderAsk}
        />
      )}
      <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center px-3">
        <CommentTray recipient={recipient} onSend={send} isSending={isSending} className="w-full max-w-sm" />
      </div>
    </div>
  )
}
