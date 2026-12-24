// The PDF assistant: MinerU text extraction (polled until done), selection cards and the side chat of a PDF.
"use client"

import { useCallback, useLayoutEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { AssistantChat, SendStopButton, useAssistantChat, useOneShotStream } from "@/components/content/AssistantChat"
import { FilePanel } from "@/features/editor/FilePanel"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { SelectionBubble } from "@/components/ui/SelectionBubble"
import { InTopBar } from "@/features/navigation/TopBarSlots"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { usePolling } from "@/hooks/usePolling"
import { useSelectionAction } from "@/hooks/useSelectionAction"
import { attachReference, rewriteImages } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"
import { baseName } from "@/lib/paths"
import { cn, errorMessage, isModKey } from "@/lib/utils"

/** Poll interval while MinerU extracts the PDF. */
const EXTRACTION_POLL_MS = 5000
const CARD_WIDTH_PX = 380
const CARD_GAP_PX = 8
/** Room a card needs below the selection before it flips above it. */
const CARD_MIN_ROOM_PX = 260
/** The extracted text's page, the look of the workbench's rendered Markdown page (`PREVIEW_PAGE`, which the editor feature may not import). */
const TEXT_PAGE = "rounded-2xl bg-page p-6 shadow-[var(--shadow-md)]"
/** Narrow, so the pages keep the space. */
const CHAT_PANEL_WIDTH_PX = 320

type PdfMarkdown =
  | { status: "loading" | "extracting" }
  | { status: "ready"; markdown: string }
  | { status: "error"; message: string; extractionFailed?: boolean }

const STATUS_MESSAGES: Record<"loading" | "extracting", string> = {
  loading: "Loading document text…",
  extracting: "Extracting document text…",
}

const EXTRACTION_FAILED = "Text could not be extracted"

const SYS_DOCUMENT = (markdown: string) =>
  `You answer questions about the PDF document below, extracted to Markdown. Base answers on the document and say when it does not cover something. Use Markdown, and LaTeX for math.\n\n<document>\n${markdown}\n</document>`

const SYS_SELECTION = (markdown: string, selection: string, page: number) =>
  `${SYS_DOCUMENT(markdown)}\n\nThe reader selected this passage on page ${page}:\n\n<selection>\n${selection}\n</selection>\n\nAnswer the reader's question about the selection briefly.`

/** The path MinerU's extraction is read by: a project's stored PDF shares the extraction of its library copy. */
function extractionPath(path: string): string {
  return path.startsWith("project/") ? `PDFs/${baseName(path)}` : path
}

/** Only mounted files, library PDFs and the project's stored PDFs carry a MinerU extraction. */
function hasExtraction(path: string): boolean {
  return path.startsWith("/") || path.startsWith("PDFs/") || path.startsWith("project/")
}

/** What an attach answer says about the PDF's text. An extraction that found none is an error to the reader, not a running one. */
function pdfMarkdownOf({ parsedMd, extractionFailed }: Attachment): PdfMarkdown {
  if (extractionFailed) return { status: "error", message: EXTRACTION_FAILED, extractionFailed }
  if (parsedMd === undefined) return { status: "extracting" }
  return parsedMd.trim() ? { status: "ready", markdown: parsedMd } : { status: "error", message: "This PDF contains no text." }
}

/** MinerU Markdown of the PDF at `path`, polled while extraction runs. Owners key by `path`, so it never changes. */
function usePdfMarkdown(path: string): PdfMarkdown {
  const [state, setState] = useState<PdfMarkdown>(() =>
    hasExtraction(path) ? { status: "loading" } : { status: "error", message: "This PDF has no text extraction." })
  const pending = state.status === "loading" || state.status === "extracting"

  usePolling(async (signal) => {
    try {
      const attachment = await attachReference(extractionPath(path))
      if (!signal.aborted) setState(pdfMarkdownOf(attachment))
    } catch (error) {
      if (!signal.aborted) setState({ status: "error", message: errorMessage(error, "Could not load the document text.") })
    }
  }, { intervalMs: pending ? EXTRACTION_POLL_MS : null, runWhileHidden: true })

  return state
}

function DocumentStatus({ pdfText }: { pdfText: PdfMarkdown }) {
  if (pdfText.status === "ready") return null
  const message = pdfText.status === "error" ? pdfText.message : STATUS_MESSAGES[pdfText.status]
  return <div role="status" className="px-4 py-2 text-[11px] text-ink-subtle">{message}</div>
}

/**
 * Wrap a PDF viewer with an LLM assistant grounded in the PDF's MinerU Markdown.
 *
 * - `chatOpen` shows the chat in the tab's file panel, closing it calls `onChatOpenChange(false)`. Its history lives as long as this component
 * - `renderChat` replaces that local chat with the owner's, e.g. the PDF's Pi chat, given the panel width and close action
 * - Selecting text opens a one-shot question card, closed by Escape or any click outside it
 */
export function PdfAssistant({ model, path, chatOpen, onChatOpenChange, renderChat, children }: {
  path: string
  model: string
  chatOpen: boolean
  onChatOpenChange: (open: boolean) => void
  renderChat?: (panel: { width: number; onClose: () => void }) => ReactNode
  children: ReactNode
}) {
  const pdfText = usePdfMarkdown(path)
  const markdown = pdfText.status === "ready" ? pdfText.markdown : ""
  const chat = useAssistantChat(model, SYS_DOCUMENT(markdown))
  const { containerRef, selected, clear: clearSelection } = usePdfSelection()
  const [asking, setAsking] = useState<PdfSelection | null>(null)
  const [showText, setShowText] = useState(false)
  const closeChat = () => onChatOpenChange(false)

  return (
    <div className="relative h-full">
      {chatOpen && (renderChat ? renderChat({ width: CHAT_PANEL_WIDTH_PX, onClose: closeChat }) : (
        <FilePanel label="Chat" bare onClose={closeChat} width={CHAT_PANEL_WIDTH_PX}>
          <DocumentStatus pdfText={pdfText} />
          <AssistantChat chat={chat} inputLabel="Ask about this PDF" disabled={pdfText.status !== "ready"} surfaceClassName="bg-surface-elevated" />
        </FilePanel>
      ))}
      {/* No scrollbar between the pages and the open chat, wheel and keys still scroll. Important: the global `* { scrollbar-width }` is unlayered */}
      {pdfText.status === "ready" && <InTopBar name="pdf">
        {/* Switch between the PDF pages and their extracted Markdown, rendered with its images */}
        <ViewSwitch label="Show" value={showText} onChange={setShowText} options={[[false, "PDF"], [true, "Text"]]} className="flex items-center gap-px rounded-md p-0.5" buttonClass="rounded px-2 py-0.5 text-[10px] font-medium transition-colors" activeClass="bg-hover text-ink" inactiveClass="text-ink-subtle hover:text-ink" />
      </InTopBar>}
      {pdfText.status === "error" && pdfText.extractionFailed && <InTopBar name="pdf">
        {/* `data-pdf-notice` keeps the bar visible, which otherwise shows on hover only */}
        <span role="status" data-pdf-notice className="whitespace-nowrap px-2 text-[10px] text-danger">{pdfText.message}</span>
      </InTopBar>}
      <div ref={containerRef} className={chatOpen ? "h-full [&_.pdf-scroll]:[scrollbar-width:none]!" : "h-full"}>
        {showText && pdfText.status === "ready"
          ? <div role="region" aria-label="Extracted text" className="h-full overflow-auto px-6 pb-6 pt-14"><div className={cn("mx-auto max-w-3xl", TEXT_PAGE)}><LaTeXMarkdown content={rewriteImages(pdfText.markdown, baseName(path))} /></div></div>
          : children}
      </div>
      {selected && (
        <SelectionBubble
          bounds={selected.anchor}
          label="Ask about selection"
          onActivate={() => { setAsking(selected); clearSelection() }}
        />
      )}
      {/* Portaled: native key and pointer events inside the card must not reach the selection listeners */}
      {asking && createPortal(
        <SelectionQuestionCard
          key={asking.id}
          selection={asking}
          pdfText={pdfText}
          model={model}
          onClose={() => setAsking(null)}
        />,
        document.body,
      )}
    </div>
  )
}

interface PdfSelection {
  id: number
  text: string
  page: number
  /** Bounds of the selection's last line, the bubble's tip touches its lower-left corner */
  anchor: DOMRect
}

/**
 * The page text selection made inside `containerRef`, set on pointer or key release.
 *
 * - Only a selection changed since the last capture counts, a click that keeps it (scrollbar) does not
 * - Cleared when the selection collapses, and on scroll or resize, which would strand the bubble
 */
function usePdfSelection() {
  const containerRef = useRef<HTMLDivElement>(null)
  const nextId = useRef(0)
  const { selected, clear } = useSelectionAction(containerRef, (container) => {
    const found = readPageSelection(container)
    return found && { ...found, id: nextId.current++ }
  })
  return { containerRef, selected, clear }
}

/** Non-empty selection starting on a PDF page inside `container`, with its page number and last line's bounds. */
function readPageSelection(container: HTMLElement): Omit<PdfSelection, "id"> | null {
  const selection = window.getSelection()
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) return null
  const text = selection.toString().trim()
  const anchor = selection.anchorNode
  const anchorElement = anchor instanceof Element ? anchor : anchor?.parentElement
  const page = anchorElement?.closest<HTMLElement>(".pdf-page[data-page-number]")
  if (!text || !page || !container.contains(page)) return null
  const range = selection.getRangeAt(0)
  const lineRects = [...range.getClientRects()].filter((rect) => rect.width > 0 && rect.height > 0)
  return { text, page: Number(page.dataset.pageNumber), anchor: lineRects.at(-1) ?? range.getBoundingClientRect() }
}

/** Below the selection, or above it when the viewport has too little room below. */
function cardPosition(anchor: DOMRect): CSSProperties {
  const left = Math.min(Math.max(anchor.left, CARD_GAP_PX), window.innerWidth - CARD_WIDTH_PX - CARD_GAP_PX)
  const roomBelow = window.innerHeight - anchor.bottom
  return roomBelow >= CARD_MIN_ROOM_PX || roomBelow >= anchor.top
    ? { left, top: anchor.bottom + CARD_GAP_PX, maxHeight: roomBelow - 2 * CARD_GAP_PX }
    : { left, bottom: window.innerHeight - anchor.top + CARD_GAP_PX, maxHeight: anchor.top - 2 * CARD_GAP_PX }
}

function isCopyShortcut(event: KeyboardEvent<HTMLInputElement>): boolean {
  return isModKey(event) && event.key.toLowerCase() === "c"
}

/** Stateless question about one selection: every question is a fresh call with the document and the selection. */
function SelectionQuestionCard({ selection, pdfText, model, onClose }: {
  selection: PdfSelection
  pdfText: PdfMarkdown
  model: string
  onClose: () => void
}) {
  const cardRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const [question, setQuestion] = useState("")
  const { text: answer, isStreaming, ask: askModel, abort, stop } = useOneShotStream(model, { appendErrors: true })
  const ready = pdfText.status === "ready"

  const close = useCallback(() => { abort(); onClose() }, [abort, onClose])
  useEscapeLayer(close)
  useLayoutEffect(() => { inputRef.current?.focus() }, [])

  // Any press outside the card closes it, including the press that starts the next selection
  useEventListener("window", "pointerdown", (event) => {
    if (!cardRef.current?.contains(event.target as Node)) close()
  }, { capture: true })

  const ask = async () => {
    if (pdfText.status !== "ready" || !question.trim()) return
    const sentQuestion = question
    setQuestion("")
    await askModel(sentQuestion, SYS_SELECTION(pdfText.markdown, selection.text, selection.page))
  }

  // Focus moved into the card, so copy still copies the page selection while the question is empty
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") { event.preventDefault(); void ask() }
    else if (isCopyShortcut(event) && !question) { event.preventDefault(); void navigator.clipboard.writeText(selection.text) }
  }

  return (
    <div
      ref={cardRef}
      role="dialog"
      aria-label={`Ask about selection on page ${selection.page}`}
      style={{ ...cardPosition(selection.anchor), width: CARD_WIDTH_PX }}
      className="fixed z-50 flex flex-col overflow-hidden rounded-2xl border border-divider/50 bg-surface shadow-[var(--shadow-lg)]"
    >
      <div className="shrink-0 border-b border-divider/50 px-3 py-2 text-[11px] text-ink-subtle">
        <span className="line-clamp-2">p. {selection.page} · {selection.text}</span>
      </div>
      {answer && (
        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2 text-[11px] leading-relaxed">
          <LaTeXMarkdown content={answer} streaming={isStreaming} />
        </div>
      )}
      {!ready && <DocumentStatus pdfText={pdfText} />}
      <div className="flex shrink-0 items-center gap-2 border-t border-divider/50 px-3 py-1.5">
        <input
          ref={inputRef}
          aria-label="Question about the selection"
          value={question}
          disabled={!ready}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={onKeyDown}
          className="flex-1 bg-transparent text-xs text-ink outline-none disabled:opacity-50"
        />
        <SendStopButton
          isStreaming={isStreaming}
          onStop={stop}
          onSend={() => void ask()}
          disabled={!question.trim() || !ready}
          sendLabel="Ask"
          className="shrink-0 p-1 text-ink-subtle hover:text-ink"
          iconClassName="h-3 w-3"
        />
      </div>
    </div>
  )
}
