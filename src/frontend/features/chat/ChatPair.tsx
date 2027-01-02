// One question and answer of a chat: the open card's content and the collapsed card's preview.
"use client"

import type { ReactNode } from "react"
import type { Attachment, Message } from "@/lib/domain/types"
import { TurnPreview, TurnSurface, usePreviewInteraction } from "@gigachad/chat-ui"
import "@gigachad/chat-ui/turn.css"
import { AssistantMessageContent, ChatMessage } from "@/features/chat/messages/ChatMessage"
import { MessageAttachments } from "@/features/conversation/MessageAttachments"
import { isImageAttachment } from "@/features/conversation/attachments"
import { ErrorText } from "@/components/ui/ErrorText"
import { VisualOutputs } from "@/components/content/VisualActions"
import { ChatToolCall } from "@/features/chat/toolRenderers"
import { toolDisplay } from "./tools"

const MAX_LABEL_LENGTH = 80

/** The question's first line, else its attachment names. */
export function pairLabel(user: Message): string {
  const clip = (s: string) => (s.length <= MAX_LABEL_LENGTH ? s : s.slice(0, MAX_LABEL_LENGTH) + "\u2026")
  if (user.content) return clip(user.content.split("\n")[0])
  const names = user.attachments?.map((a) => a.name).join(", ")
  return names ? clip(names) : "(empty)"
}

/** Only the answer's head until the reader scrolls or focuses the preview. */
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

function questionImages(user: Message): Attachment[] {
  return (user.attachments ?? []).filter(isImageAttachment)
}

/** A collapsed pair's preview: question images, used tools, answer head and failure; null when it has none of them. */
export function chatPairPreview(props: ChatPairPreviewProps): ReactNode {
  const { user, assistant } = props
  const hasPreview = assistant.content || assistant.failure || assistant.tool_calls?.length || questionImages(user).length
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
      <ErrorText className="whitespace-pre-wrap break-words">{assistant.failure}</ErrorText>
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
  /** The answer streams and neither side has actions. */
  isStreaming: boolean
  onCollapse?: () => void
  onAttachmentClick?: (messageIndex: number, attachment: Attachment) => void
  onEdit?: (index: number, text: string) => void
  /** Counts the pairs after the one whose question is at message `index`. */
  laterTurnsOf?: (index: number) => number
  onBranch?: (qaIndex: number) => void
  /** Set while a search hit is revealed in this answer: each new value opens its reasoning. */
  reasoningRevealSeq?: number
}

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
          failure={assistant.failure}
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
