/**
 * One question and answer of a chat: the open card's content and the collapsed card's preview, rendered by `ConversationColumn`.
 * Invariant: props stay equal for a settled pair, so a streamed frame skips it.
 */
"use client"

import type { ReactNode } from "react"
import type { Attachment, Message } from "@/lib/domain/types"
import { TurnPreview, TurnSurface, usePreviewInteraction } from "@gigachad/chat-ui"
import "@gigachad/chat-ui/turn.css"
import { AssistantMessageContent, ChatMessage } from "@/features/chat/messages/ChatMessage"
import { MessageAttachments } from "@/features/conversation/MessageAttachments"
import { isImageAttachment } from "@/features/conversation/attachments"
import { VisualOutputs } from "@/components/content/VisualActions"
import { ChatToolCall } from "@/features/chat/toolRenderers"
import { toolDisplay } from "./tools"

const MAX_LABEL_LENGTH = 80

/** One-line label for a collapsed question: its first line, else the attachment names. */
export function pairLabel(user: Message): string {
  const clip = (s: string) => (s.length <= MAX_LABEL_LENGTH ? s : s.slice(0, MAX_LABEL_LENGTH) + "\u2026")
  if (user.content) return clip(user.content.split("\n")[0])
  const names = user.attachments?.map((a) => a.name).join(", ")
  return names ? clip(names) : "(empty)"
}

/** The head of a collapsed answer until the reader scrolls or focuses the preview: a collapsed card then holds a fraction of its elements. */
function CollapsedAnswer({ content }: { content: string }) {
  const { full, attach } = usePreviewInteraction()
  return <div ref={attach} className="contents"><AssistantMessageContent content={content} headOnly={!full} compact /></div>
}

interface ChatPairPreviewProps {
  user: Message
  assistant: Message
  /** Index of the user message in the full message list. */
  globalIndex: number
  onAttachmentClick?: (messageIndex: number, attachment: Attachment) => void
}

/** The question's image attachments, what a collapsed card previews. */
function questionImages(user: Message): Attachment[] {
  return (user.attachments ?? []).filter(isImageAttachment)
}

/**
 * A collapsed pair's preview: the question's images, the tools its answer used and the answer's head; null when it has none of them.
 * The column renders it near the viewport only. Props stay equal for a settled pair, so a streamed frame skips it.
 */
export function chatPairPreview(props: ChatPairPreviewProps): ReactNode {
  const { user, assistant } = props
  const hasPreview = assistant.content || assistant.tool_calls?.length || questionImages(user).length
  return hasPreview ? <ChatPairPreview {...props} /> : null
}

function ChatPairPreview({ user, assistant, globalIndex, onAttachmentClick }: ChatPairPreviewProps) {
  const images = questionImages(user)
  const tools = (assistant.tool_calls ?? []).map((call) => {
    const { icon: Icon, label } = toolDisplay(call.name)
    return { key: call.id, label, icon: <Icon size={14} aria-hidden="true" /> }
  })
  return (
    <TurnPreview tools={tools}>
      {images.length > 0 && <MessageAttachments attachments={images} onClick={(attachment) => onAttachmentClick?.(globalIndex, attachment)} />}
      {assistant.content ? <CollapsedAnswer content={assistant.content} /> : null}
    </TurnPreview>
  )
}

interface ChatPairBodyProps {
  user: Message
  assistant: Message
  /** Index of the user message in the full message list. */
  globalIndex: number
  /** Position among the pairs. */
  qaIndex: number
  /** The pair is live: its answer streams and neither side has actions. */
  isStreaming: boolean
  /** Unset for a live pair. */
  onCollapse?: () => void
  onAttachmentClick?: (messageIndex: number, attachment: Attachment) => void
  /** The question's edit with the new text. Unset -> no edit action. */
  onEdit?: (index: number, text: string) => void
  /** Counts the pairs after the one whose question is at message `index`, removed by an edit: read when an edit is submitted. */
  laterTurnsOf?: (index: number) => number
  onBranch?: (qaIndex: number) => void
  /** Set while a search hit is revealed in this answer: each new value opens its reasoning. */
  reasoningRevealSeq?: number
}

/** An open pair's card content: the question, its tool calls and the answer. Props stay equal for a settled pair, so a streamed frame skips it. */
export function ChatPairBody({ user, assistant, globalIndex, qaIndex, isStreaming, onCollapse, onAttachmentClick, onEdit, laterTurnsOf, onBranch, reasoningRevealSeq }: ChatPairBodyProps) {
  return (
    <VisualOutputs>
      <ChatMessage
        role="user"
        content={user.content}
        attachments={user.attachments}
        index={globalIndex}
        isStreaming={isStreaming}
        onAttachmentClick={onAttachmentClick}
        onEdit={onEdit}
        laterTurnsOf={laterTurnsOf}
        onCollapse={onCollapse}
      />
      {assistant.tool_calls?.length ? (
        <TurnSurface>
          <div className="px-6 py-3">
            {assistant.tool_calls.map((call) => <ChatToolCall key={call.id} record={call} />)}
          </div>
        </TurnSurface>
      ) : null}
      <TurnSurface>
        <ChatMessage
          role="assistant"
          content={assistant.content}
          toolRunning={assistant.tool_calls?.some((c) => c.status === "running")}
          isStreaming={isStreaming}
          index={globalIndex}
          onBranch={onBranch && (() => onBranch(qaIndex))}
          reasoningRevealSeq={reasoningRevealSeq}
        />
      </TurnSurface>
    </VisualOutputs>
  )
}
