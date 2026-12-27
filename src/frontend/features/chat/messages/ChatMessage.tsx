/**
 * One message of a chat: a question with its attachments, or an answer with its reasoning folded (split in `answerSegments.ts`).
 * - Copying an answer takes its text without the reasoning
 * - `data-chat-text` tags the searched text; a hit revealed in an answer needs its reasoning mounted (`reasoningRevealSeq`, set by `ChatContainer`)
 * - The texts between an answer's reasoning share one outline and one set of heading links: they are direct children of the answer's element (`anchors.ts`)
 * - Trap: a handler or object created per render re-renders a settled message on every streamed frame
 */
"use client"

import { motion, useReducedMotion } from "framer-motion"
import { memo, useCallback, useId, useMemo, useRef, useState } from "react"
import { Brain } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { followAnchorLink } from "@/components/content/markdown/anchors"
import { Outline } from "@/components/content/markdown/Outline"
import { TurnAnswer, TurnQuestion } from "@/features/conversation/TurnQuestion"
import { answerText, segmentsHead, splitAnswer } from "@/lib/answerSegments"
import { MessageAttachments } from "@/features/conversation/MessageAttachments"
import type { Attachment } from "@/lib/domain/types"

const PULSE_DURATION_S = 1.4
const PULSE_SCALE_PEAK = 1.12
const THINKING_PULSE = { scale: [1, PULSE_SCALE_PEAK, 1], transition: { repeat: Infinity, duration: PULSE_DURATION_S, ease: "easeInOut" as const } }
const AT_REST = { scale: 1 }
const THOUGHT_VERTICAL_SPACING = "my-3"

interface ChatMessageProps {
  role: "user" | "assistant"
  content: string
  index: number
  /** The question's edit, confirmed first when later pairs go with it. */
  onEdit?: (index: number, text: string) => void
  /** Counts the pairs after the one at `index`, for the edit's confirmation. */
  laterTurnsOf?: (index: number) => number
  /** The answer's branch. */
  onBranch?: (index: number) => void
  /** A tool call of this message is still running; suppresses the "Processing…" placeholder (ChatContainer renders the tool element). */
  toolRunning?: boolean
  isStreaming?: boolean
  attachments?: Attachment[]
  /** Opens an attachment of the message at `index`: a stable handler, this message binds its index (a closure per render would re-render the question on every streamed frame). */
  onAttachmentClick?: (messageIndex: number, attachment: Attachment) => void
  /** Makes the question's avatar and top strip collapse the pair, alongside a keyboard-accessible chevron. */
  onCollapse?: () => void
  /** See `AssistantMessageContent`. */
  reasoningRevealSeq?: number
}

interface AssistantMessageContentProps {
  content: string
  isStreaming?: boolean
  compact?: boolean
  /** Only the first part of the answer's text, for a collapsed card. */
  headOnly?: boolean
  /** Each new value opens the answer's reasoning: a search hit is revealed in this answer. */
  reasoningRevealSeq?: number
}

/** Reasoning folded to its header, mounted only while open. The header is a button: the search skips a button's text, so its label is no hit. */
function ReasoningFold({ reasoning, isThinking, revealSeq }: { reasoning: string; isThinking: boolean; revealSeq?: number }) {
  const contentId = useId()
  const reduceMotion = useReducedMotion()
  const [isOpen, setIsOpen] = useState(revealSeq !== undefined)
  const [seenRevealSeq, setSeenRevealSeq] = useState(revealSeq)
  if (revealSeq !== seenRevealSeq) {
    setSeenRevealSeq(revealSeq)
    if (revealSeq !== undefined) setIsOpen(true)
  }

  return (
    <div className={`${THOUGHT_VERTICAL_SPACING} pl-4`}>
      <button
        type="button"
        aria-expanded={isOpen}
        aria-controls={isOpen ? contentId : undefined}
        onClick={() => setIsOpen(!isOpen)}
        className="group/reason w-full cursor-pointer select-none flex items-center gap-1.5 text-left text-[10px] text-ink-subtle hover:text-ink transition-colors"
      >
        <motion.span
          animate={isThinking && !reduceMotion ? THINKING_PULSE : AT_REST}
          className="inline-flex"
        >
          <Brain className="h-3 w-3 text-ink-muted group-hover/reason:text-ink transition-colors" />
        </motion.span>
        <span className="font-medium tracking-wide uppercase group-hover/reason:text-ink transition-colors">Reasoning</span>
      </button>
      {isOpen && (
        <div id={contentId} className="mt-1 border-l-2 border-divider/80 pl-4 opacity-80">
          <LaTeXMarkdown content={reasoning} streaming={isThinking} compact />
        </div>
      )}
    </div>
  )
}

/** An answer: its text with each reasoning block folded where the model wrote it. */
export function AssistantMessageContent({ content, isStreaming = false, compact, headOnly = false, reasoningRevealSeq }: AssistantMessageContentProps) {
  const answerRef = useRef<HTMLDivElement>(null)
  const segments = useMemo(() => {
    const all = splitAnswer(content, isStreaming)
    return headOnly ? segmentsHead(all) : all
  }, [content, isStreaming, headOnly])

  return (
    <div ref={answerRef} className="relative text-ink" onClick={followAnchorLink}>
      {!compact && !isStreaming && <Outline root={answerRef} />}
      {segments.map((segment, index) => {
        if (segment.kind === "reasoning") {
          return <ReasoningFold key={index} reasoning={segment.text} isThinking={isStreaming && segment.isUnfinished} revealSeq={reasoningRevealSeq} />
        }
        const isGrowing = isStreaming && index === segments.length - 1
        return <LaTeXMarkdown key={index} content={segment.text} streaming={isGrowing} compact={compact} />
      })}
    </div>
  )
}

function ChatMessageInner({ role, content, index, onEdit, laterTurnsOf, onBranch, toolRunning, isStreaming, attachments, onAttachmentClick, onCollapse, reasoningRevealSeq }: ChatMessageProps) {
  const isUser = role === "user"
  const openAttachment = useCallback((attachment: Attachment) => onAttachmentClick?.(index, attachment), [onAttachmentClick, index])
  const body = (
    <>
      {isUser ? (
        <>
          {content && <div data-chat-text={`${index}:user`}><LaTeXMarkdown content={content} /></div>}
          {attachments && attachments.length > 0 && (
            <MessageAttachments attachments={attachments} onClick={openAttachment} />
          )}
        </>
      ) : content ? (
        <div data-chat-text={`${index}:assistant`}>
          <AssistantMessageContent
            content={content}
            isStreaming={isStreaming}
            reasoningRevealSeq={reasoningRevealSeq}
          />
        </div>
      ) : isStreaming && !toolRunning ? (
        <span role="status" aria-label="Waiting for the reply" className="inline-block h-2 w-2 animate-pulse rounded-full bg-ink" />
      ) : null}
    </>
  )
  if (isUser) {
    return (
      <TurnQuestion
        text={content}
        live={isStreaming}
        onEdit={onEdit && ((text) => onEdit(index, text))}
        laterTurns={laterTurnsOf && (() => laterTurnsOf(index))}
        onCollapse={onCollapse}
      >
        {body}
      </TurnQuestion>
    )
  }
  return (
    <TurnAnswer
      text={answerText(content)}
      live={isStreaming}
      onBranch={onBranch && (() => onBranch(index))}
      branchLabel="Branch conversation from this point"
      tail="text"
    >
      {body}
    </TurnAnswer>
  )
}

export const ChatMessage = memo(ChatMessageInner)
