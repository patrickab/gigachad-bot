// The editor of a Markdown file in the file panel: its rendered page, edited block by block, or its source text.
"use client"

import { useEffect, useEffectEvent, useRef, useState, type ReactNode } from "react"
import { BookOpen, Code } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { withBlockBelow } from "@/components/content/markdown/insertBlock"
import { blocksShownBy } from "@/components/content/markdown/sourceBlocks"
import { PictureHost } from "@/components/diagram/PictureHost"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { IconButton } from "@/components/ui/IconButton"
import { useFileOpening } from "@/hooks/useFileOpening"
import { dirName } from "@/lib/paths"
import { cn, errorMessage, isModKey } from "@/lib/utils"
import { storePastedImages, storePlotImage } from "./clipboardPaste"
import { ConsoleEditor } from "./ConsoleEditor"
import { LOAD_MESSAGES } from "./FilePanel"
import { InsertVisual, loadDiagram } from "./InsertVisual"
import { useSavesOnMove } from "./openDocuments"
import { followFileLink, isToolArtifact } from "./useEditorView"
import { useMarkdownDocument } from "./useMarkdownDocument"

/** What an owner lays over the rendered page, e.g. comments. */
export interface MarkdownPageView {
  /** The element that holds the page. */
  page: HTMLElement
  text: string
  settle: () => Promise<boolean>
}

interface MarkdownEditorProps {
  /** Absolute disk path. A new one is the same file renamed: key the editor so that another file is another editor. */
  path: string
  /** The project whose saved visuals are offered beside the global ones, null for a file outside any. */
  projectSlug: string | null
  /** A clicked `#file:<path>` link. */
  onNavigate?: (path: string) => void
  /** Bring the block at this 1-based line into view, again for every new object. */
  at?: { line: number } | null
  /** Room below the page for what `renderOver` pins there. */
  bottomPadding?: number
  renderOver?: (view: MarkdownPageView) => ReactNode
}

/** The rendered block that holds 1-based `line` of `source`, undefined until it is drawn. */
function blockAtLine(page: HTMLElement, source: string, line: number): Element | undefined {
  const elements = [...page.querySelector("[data-markdown-root] > div")?.children ?? []]
  const offset = source.split("\n").slice(0, line - 1).join("\n").length
  const index = blocksShownBy(elements, source)?.findLastIndex((block) => block.from <= offset + 1) ?? -1
  return elements[Math.max(index, 0)]
}

export function MarkdownEditor({ path, projectSlug, onNavigate, at = null, bottomPadding = 0, renderOver }: MarkdownEditorProps) {
  const [notice, setNotice] = useState<string | null>(null)
  const { text, loadError, editPage, typeSource, settle, settleToLeave } = useMarkdownDocument(path, setNotice)
  const [isSource, setIsSource] = useState(false)
  const [page, setPage] = useState<HTMLElement | null>(null)
  const [source, setSource] = useState<HTMLElement | null>(null)
  useSavesOnMove(path, settleToLeave)
  useFileOpening(path, text !== null, loadError !== null)

  const latestText = useRef(text)
  useEffect(() => { latestText.current = text }, [text])
  const insert = (block: string) => {
    if (latestText.current === null) return
    const cursor = source?.querySelector("textarea")?.selectionStart ?? null
    const next = withBlockBelow(latestText.current, cursor, block)
    if (isSource) typeSource(next)
    else editPage(next)
  }
  const insertPasted = useEffectEvent(insert)
  const currentPath = useEffectEvent(() => path)
  useEffect(() => {
    if (source) storePastedImages(source, () => currentPath(), { onStored: ({ reference }) => insertPasted(reference), onFailed: setNotice })
  }, [source])

  // Text that could not be stored stays in the source view, the page would show it as if it were
  const switchView = async () => { if (await settle()) setIsSource(!isSource) }

  const isDrawn = page !== null && text !== null
  const revealed = useRef<object | null>(null)
  const revealLine = useEffectEvent((target: { line: number }) => {
    // The page is drawn anew after the source view, the user has moved on since
    if (revealed.current === target) return
    if (!page) {
      if (isSource) void settle().then((isSettled) => { if (isSettled) setIsSource(false) })
      return
    }
    const reveal = () => {
      const block = blockAtLine(page, latestText.current ?? "", target.line)
      if (!block) return false
      block.scrollIntoView({ block: "center" })
      revealed.current = target
      return true
    }
    if (reveal()) return
    // The renderer loads on demand
    const drawing = new MutationObserver(() => { if (reveal()) drawing.disconnect() })
    drawing.observe(page, { childList: true, subtree: true })
    return () => drawing.disconnect()
  })
  useEffect(() => at ? revealLine(at) : undefined, [at, isDrawn])

  // A later read that fails leaves the text open
  if (text === null) {
    return loadError
      ? <div className="flex min-h-0 flex-1 items-center justify-center text-xs text-ink-faint">{LOAD_MESSAGES[loadError]}</div>
      : <LoadingPlaceholder size="fill" />
  }

  const isArtifact = isToolArtifact(path, text)
  return (
    <div
      className="flex min-h-0 flex-1 flex-col"
      onKeyDown={(event) => {
        if (!isModKey(event) || event.key !== "s") return
        event.preventDefault()
        void settle()
      }}
    >
      {isSource ? (
        <div ref={setSource} className="mx-3 flex min-h-0 flex-1 flex-col overflow-hidden rounded-lg bg-paper [&_pre]:shadow-none!">
          <ConsoleEditor value={text} onChange={typeSource} language="markdown" label="Markdown source" placeholder="" />
        </div>
      ) : (
        <div className="relative min-h-0 flex-1">
          <div className="h-full overflow-y-auto" onClick={(event) => followFileLink(event, onNavigate)}>
            <PictureHost ref={setPage} isFilled={isArtifact} className={cn("min-h-full px-6 py-4", isArtifact && "h-full")} style={{ paddingBottom: bottomPadding || undefined }}>
              {isArtifact
                ? <LaTeXMarkdown content={text} />
                : <LaTeXMarkdown outline content={text} imageDirectory={dirName(path)} onContentChange={editPage} savesWhileTyping />}
            </PictureHost>
          </div>
          {page && !isArtifact && renderOver?.({ page, text, settle })}
        </div>
      )}
      <div className="flex h-7 shrink-0 items-center gap-1 px-3">
        <span role="status" className="min-w-0 flex-1 truncate text-[11px] text-danger" title={notice ?? undefined}>{notice}</span>
        <InsertVisual
          projectSlug={projectSlug}
          onPlot={async (plot) => insert((await storePlotImage(path, plot)).reference)}
          onDiagram={async (diagram) => insert(await loadDiagram(diagram))}
          onError={(cause) => setNotice(errorMessage(cause, "Could not insert"))}
        />
        <IconButton icon={isSource ? BookOpen : Code} label={isSource ? "Show the page" : "Show the source"} onClick={() => void switchView()} />
      </div>
    </div>
  )
}
