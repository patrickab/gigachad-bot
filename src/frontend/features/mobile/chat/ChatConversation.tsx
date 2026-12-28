// One chat at phone width: its messages with their tool calls and reasoning, and the composer with the model picker.
"use client"

import { Fragment, memo, useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react"
import { VisualOutputs } from "@/components/content/VisualActions"
import { ErrorText } from "@/components/ui/ErrorText"
import { PlotCallBody } from "@/features/chat/toolRenderers"
import { useResourceOnMount } from "@/hooks/useResource"
import { splitAnswer } from "@/lib/answerSegments"
import { modelsResource, type Json } from "@/lib/client"
import type { Message, ToolCallRecord } from "@/lib/domain/types"
import { cancelInteraction, handOutTrace, interactionPainted, setStreaming } from "@/lib/perf"
import { rememberLastModel, useUserSetting } from "@/lib/settings/userSettings"
import { readDraft, submitDraft, updateDraft, useDraft, type DraftMessage } from "../drafts"
import { MobileComposer, type ComposerSendMode } from "../MobileComposer"
import { AssistantMessage, ReasoningBlock, ToolCallRow, UserMessage } from "../thread/transcriptParts"
import { useShownSurface } from "../ui"
import { servedModel } from "@/lib/models"
import { ChatModelPicker } from "./ChatModelPicker"
import { chatDraftKey } from "./newChat"
import type { ChatSession } from "./useChatSession"

const BOTTOM_SLACK_PX = 48

function isNearBottom(scroller: HTMLElement): boolean {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < BOTTOM_SLACK_PX
}

function toolOutput(call: ToolCallRecord): string | undefined {
  if (call.status === "running") return undefined
  return call.error ?? call.summary ?? ""
}

function AnswerContent({ content, isStreaming }: { content: string; isStreaming: boolean }) {
  const segments = splitAnswer(content, isStreaming)
  if (segments.length === 0) return isStreaming ? <AssistantMessage text="" streaming /> : null
  return segments.map((segment, index) => (
    segment.kind === "reasoning"
      ? <ReasoningBlock key={index} text={segment.text} />
      : <AssistantMessage key={index} text={segment.text} streaming={isStreaming && index === segments.length - 1} />
  ))
}

const ChatMessageView = memo(function ChatMessageView({ message, isStreaming }: { message: Message; isStreaming: boolean }) {
  if (message.role === "user") {
    const attachmentNames = (message.attachments ?? []).map((attachment) => attachment.name)
    return <UserMessage text={message.content} contextLabels={attachmentNames} />
  }
  if (message.role !== "assistant") return null
  return (
    <div className="flex min-w-0 flex-col gap-1">
      {(message.tool_calls ?? []).map((call) => (
        <Fragment key={call.id}>
          <ToolCallRow
            name={call.name}
            // Tool arguments are the decoded JSON the model sent
            input={call.arguments as Json}
            output={toolOutput(call)}
            isError={call.status === "error"}
            isRunning={call.status === "running"}
          />
          {call.status !== "error" && <VisualOutputs><PlotCallBody record={call} /></VisualOutputs>}
        </Fragment>
      ))}
      <AnswerContent content={message.content} isStreaming={isStreaming} />
    </div>
  )
})

function ChatMessages({ messages, isStreaming, outgoing }: { messages: Message[]; isStreaming: boolean; outgoing: DraftMessage | null }) {
  const scrollerRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  const isFollowingRef = useRef(true)

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (scroller && isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight
  }, [messages, outgoing])

  // Formulas and images get their height after the text is drawn
  useEffect(() => {
    const [scroller, list] = [scrollerRef.current, listRef.current]
    if (!scroller || !list || typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(() => { if (isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight })
    observer.observe(list)
    return () => observer.disconnect()
  }, [])

  return (
    <div
      ref={scrollerRef}
      onScroll={(event) => { isFollowingRef.current = isNearBottom(event.currentTarget) }}
      className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
    >
      <ol ref={listRef} aria-label="Chat" className="flex flex-col gap-2 px-3 py-3">
        {messages.map((message, index) => (
          <li key={index}>
            <ChatMessageView message={message} isStreaming={isStreaming && index === messages.length - 1} />
          </li>
        ))}
        {outgoing && !isStreaming && (
          <li className="opacity-50"><UserMessage text={outgoing.text} contextLabels={outgoing.files.map((file) => file.name)} /></li>
        )}
      </ol>
    </div>
  )
}

function useChatMarks({ historyFile, chat, messages, isStreaming, error }: ChatSession) {
  const isLoaded = chat !== null
  const messageCount = messages.length
  useShownSurface("chat", { count: isLoaded ? messageCount : undefined, isReady: isLoaded })

  useEffect(() => {
    if (!isLoaded) return
    interactionPainted("open_chat", "complete", { key: historyFile, count: messageCount })
    interactionPainted("new_session", "ready")
  }, [historyFile, isLoaded, messageCount])
  const isUnreadable = !isLoaded && error !== null
  useEffect(() => {
    if (!isUnreadable) return
    cancelInteraction("open_chat")
    cancelInteraction("new_session")
  }, [isUnreadable])

  // Marked once the request is out, so that it carries the trace of `send`
  const key = chatDraftKey(historyFile)
  useEffect(() => {
    if (isStreaming) interactionPainted("send", "own_message", { key })
  }, [key, isStreaming, messageCount])
  const reply = messages.at(-1)
  const hasReply = reply?.role === "assistant" && (reply.content !== "" || (reply.tool_calls?.length ?? 0) > 0)
  useEffect(() => {
    if (hasReply) interactionPainted("send", "first_output", { key })
  }, [key, hasReply])

  useEffect(() => {
    setStreaming(isStreaming)
    return () => setStreaming(false)
  }, [isStreaming])
}

export function ChatConversation({ session }: { session: ChatSession }) {
  const { historyFile, chat, messages, isStreaming, error, send, interrupt } = session
  const draftKey = chatDraftKey(historyFile)
  const { outgoing, model: draftModel } = useDraft(draftKey)
  const catalog = useResourceOnMount(modelsResource)
  const [pickedModel, setPickedModel] = useState<string | null>(null)
  const [lastModel] = useUserSetting("last_model")
  const model = pickedModel ?? servedModel(catalog.value, draftModel ?? lastModel)
  useChatMarks(session)

  const sendWithModel = async (text: string, _mode: ComposerSendMode, files: readonly File[]) => {
    if (!model) throw new Error("Pick a model first")
    rememberLastModel(model)
    await send(text, model, files)
  }

  const stop = async () => {
    interrupt()
    return { text: "", files: [] }
  }

  const sendFirst = useEffectEvent(() => {
    const { isSentOnOpen, model: firstModel } = readDraft(draftKey)
    if (!isSentOnOpen || !firstModel) return
    updateDraft(draftKey, { isSentOnOpen: false })
    // Before the send: the chat's creation took the trace of `new_session`, the message carries that of `send`
    handOutTrace("send")
    void submitDraft(draftKey, (first) => send(first.text, firstModel, first.files))
  })
  const isLoaded = chat !== null
  useEffect(() => { if (isLoaded) sendFirst() }, [isLoaded])

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ErrorText className="px-3 py-1">{error ?? catalog.error}</ErrorText>
      {!chat && !error && <p className="px-3 py-2 text-sm text-ink-faint">Loading…</p>}
      <ChatMessages messages={messages} isStreaming={isStreaming} outgoing={outgoing} />
      <MobileComposer
        isRunning={isStreaming}
        disabled={!chat}
        onSend={sendWithModel}
        onInterrupt={stop}
        accept="*/*"
        draftKey={draftKey}
        sendRecord={{ key: draftKey }}
        controls={<ChatModelPicker catalog={catalog.value} current={model} onChange={setPickedModel} />}
      />
    </div>
  )
}
