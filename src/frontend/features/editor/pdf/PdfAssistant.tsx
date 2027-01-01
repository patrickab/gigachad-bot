// Wraps a PDF viewer with a model: a side chat, questions and comments on selected text, and the extracted text.
"use client"

import { useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { CommentTray } from "@/components/content/passages/CommentTray"
import { AskCard } from "@/components/content/passages/PassageCards"
import { Passages, type AskProps } from "@/components/content/passages/Passages"
import { useSendComments } from "@/components/content/passages/useSendComments"
import { AssistantChat, useAssistantChat, useOneShotStream } from "@/components/content/AssistantChat"
import { CHAT_PANEL_WIDTH_PX, FilePanel } from "@/features/editor/FilePanel"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { ErrorText } from "@/components/ui/ErrorText"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { PREVIEW_PAGE } from "@/components/ui/pages"
import { usePolling } from "@/hooks/usePolling"
import { useOutgoing, type OutgoingText, type Opening } from "@/hooks/useOutgoing"
import { attachReference, rewriteImages } from "@/lib/client"
import type { Attachment } from "@/lib/domain/types"
import { baseName } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { PDF_SCOPES, readPdfPassage } from "@/components/content/pdf/pdfPassages"

const EXTRACTION_POLL_MS = 5000

type PdfMarkdown =
  | { status: "loading" | "extracting" }
  | { status: "ready"; markdown: string }
  | { status: "error"; message: string; extractionFailed?: boolean; advice?: string | null }

const STATUS_MESSAGES: Record<"loading" | "extracting", string> = {
  loading: "Loading document text…",
  extracting: "Extracting document text…",
}

const EXTRACTION_FAILED = "Text could not be extracted"

const SYS_DOCUMENT = (markdown: string) =>
  `You answer questions about the PDF document below, extracted to Markdown. Base answers on the document and say when it does not cover something. Use Markdown, and LaTeX for math.\n\n<document>\n${markdown}\n</document>`

const SYS_SELECTION = (markdown: string, selection: string, page: number) =>
  `${SYS_DOCUMENT(markdown)}\n\nThe reader selected this passage on page ${page}:\n\n<selection>\n${selection}\n</selection>\n\nAnswer the reader's question about the selection briefly.`

function hasExtraction(path: string): boolean {
  return path.startsWith("/") || path.startsWith("PDFs/") || path.startsWith("project/")
}

function pdfMarkdownOf({ parsedMd, extractionFailed, extractionAdvice }: Attachment): PdfMarkdown {
  if (extractionFailed) return { status: "error", message: EXTRACTION_FAILED, extractionFailed, advice: extractionAdvice }
  if (parsedMd === undefined) return { status: "extracting" }
  return parsedMd.trim() ? { status: "ready", markdown: parsedMd } : { status: "error", message: "This PDF contains no text." }
}

/** MinerU Markdown of the PDF, polled while extraction runs. `path` must stay the same for one mount. */
function usePdfMarkdown(path: string): PdfMarkdown {
  const [state, setState] = useState<PdfMarkdown>(() =>
    hasExtraction(path) ? { status: "loading" } : { status: "error", message: "This PDF has no text extraction." })
  const pending = state.status === "loading" || state.status === "extracting"

  usePolling(async (signal) => {
    try {
      const attachment = await attachReference(path)
      if (!signal.aborted) setState(pdfMarkdownOf(attachment))
    } catch (error) {
      if (!signal.aborted) setState({ status: "error", message: errorMessage(error, "Could not load the document text.") })
    }
  }, { intervalMs: pending ? EXTRACTION_POLL_MS : null, runWhileHidden: true })

  return state
}

function statusText(pdfText: Exclude<PdfMarkdown, { status: "ready" }>): string {
  if (pdfText.status !== "error") return STATUS_MESSAGES[pdfText.status]
  return pdfText.advice ? `${pdfText.message}. ${pdfText.advice}` : pdfText.message
}

function DocumentStatus({ pdfText }: { pdfText: PdfMarkdown }) {
  if (pdfText.status === "ready") return null
  return <div role="status" className="px-4 py-2 text-[11px] text-ink-subtle">{statusText(pdfText)}</div>
}

/**
 * A PDF viewer with an assistant that answers from the PDF's text.
 *
 * - The built-in chat lives as long as this component
 * - `renderChat` replaces it, and only then can selected text be commented on: the comments go to that chat
 */
export function PdfAssistant({ model, path, chatOpen, onChatOpenChange, renderChat, children }: {
  path: string
  model: string
  chatOpen: boolean
  /** Answers whether an opened chat came into view. */
  onChatOpenChange: (open: boolean) => Opening
  renderChat?: (panel: { width: number; onClose: () => void; outgoing: OutgoingText | null }) => ReactNode
  children: ReactNode
}) {
  const pdfText = usePdfMarkdown(path)
  const markdown = pdfText.status === "ready" ? pdfText.markdown : ""
  const chat = useAssistantChat(model, SYS_DOCUMENT(markdown))
  const [pages, setPages] = useState<HTMLElement | null>(null)
  const recipient = `document:${path}`
  const [sendError, setSendError] = useState<string | null>(null)
  const { outgoing, submit } = useOutgoing({ isOpen: chatOpen, open: () => onChatOpenChange(true) })
  const { isSending, send } = useSendComments(recipient, { submit, onError: setSendError })
  const [showText, setShowText] = useState(false)
  const closeChat = () => onChatOpenChange(false)

  return (
    <div className="relative h-full">
      {chatOpen && (renderChat ? renderChat({ width: CHAT_PANEL_WIDTH_PX, onClose: closeChat, outgoing }) : (
        <FilePanel label="Chat" bare onClose={closeChat} width={CHAT_PANEL_WIDTH_PX}>
          <DocumentStatus pdfText={pdfText} />
          <AssistantChat chat={chat} inputLabel="Ask about this PDF" disabled={pdfText.status !== "ready"} surfaceClassName="bg-surface-elevated" />
        </FilePanel>
      ))}
      {pdfText.status === "ready" && <InTopBar name="pdf">
        <ViewSwitch label="Show" value={showText} onChange={setShowText} options={[[false, "PDF"], [true, "Text"]]} className="flex items-center gap-px rounded-md p-0.5" buttonClass="rounded px-2 py-0.5 text-[10px] font-medium transition-colors" activeClass="bg-hover text-ink" inactiveClass="text-ink-subtle hover:text-ink" />
      </InTopBar>}
      {pdfText.status === "error" && pdfText.extractionFailed && <InTopBar name="pdf">
        {/* `data-pdf-notice` keeps the bar visible, which otherwise shows on hover only */}
        <span role="status" data-pdf-notice className="max-w-lg whitespace-normal px-2 text-[10px] text-danger">{pdfText.message}</span>
      </InTopBar>}
      {/* No scrollbar between the pages and the open chat. `!`: the global `* { scrollbar-width }` is unlayered */}
      <div ref={setPages} className={chatOpen ? "h-full [&_.pdf-scroll]:[scrollbar-width:none]!" : "h-full"}>
        {showText && pdfText.status === "ready"
          ? <div role="region" aria-label="Extracted text" className="h-full overflow-auto px-6 pb-6 pt-14"><div className={cn("mx-auto max-w-3xl", PREVIEW_PAGE)}><LaTeXMarkdown content={rewriteImages(pdfText.markdown, baseName(path))} /></div></div>
          : children}
      </div>
      {pages && !showText && (
        <Passages
          root={pages}
          recipient={recipient}
          scopes={PDF_SCOPES}
          read={(range) => readPdfPassage(range, { key: path, name: path, isReadable: false })}
          canComment={renderChat !== undefined}
          renderAsk={(ask) => <PdfAsk {...ask} pdfText={pdfText} model={model} />}
        />
      )}
      <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex flex-col items-center px-3">
        {/* Down here the advice stays readable while the owner's chat takes the panel */}
        {pdfText.status === "error" && pdfText.advice && (
          <p className="pointer-events-auto mb-1 max-w-lg select-text rounded-md bg-surface px-3 py-1 text-xs text-ink-subtle shadow-[var(--shadow-md)]">{pdfText.advice}</p>
        )}
        {renderChat && <>
          <ErrorText className="mb-1">{sendError}</ErrorText>
          <CommentTray recipient={recipient} onSend={send} isSending={isSending} className="w-full max-w-sm" />
        </>}
      </div>
    </div>
  )
}

function PdfAsk({ passage, pdfText, model, isHidden, onClose }: AskProps & { pdfText: PdfMarkdown; model: string }) {
  const { text, isStreaming, error, ask, abort, stop } = useOneShotStream(model)
  const [refusal, setRefusal] = useState<string | null>(null)
  return (
    <AskCard
      bounds={passage.bounds}
      quote={`p. ${passage.page} · ${passage.text}`}
      isHidden={isHidden}
      onClose={() => { abort(); onClose() }}
      answer={{
        answer: text,
        isStreaming,
        error: refusal ?? error,
        stop,
        ask: (question) => {
          if (pdfText.status !== "ready") {
            setRefusal(statusText(pdfText))
            return false
          }
          setRefusal(null)
          void ask(question, SYS_SELECTION(pdfText.markdown, passage.text, passage.page ?? 1))
          return true
        },
      }}
    />
  )
}
