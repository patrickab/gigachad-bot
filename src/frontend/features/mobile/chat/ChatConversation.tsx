// One saved chat at phone width: its messages with the thread view's transcript parts, and the composer with the model picker.
// - Tool calls of a reply show as one line each, above its text, and open their arguments and result on tap
// - While a reply streams the composer offers only Stop: chats have no steer or follow-up
// - Follows the bottom while the reader is there; scrolled up, streamed text does not move the view
// - Fills its parent (`h-full`)
"use client"

import { memo, useLayoutEffect, useRef, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { useResourceOnMount } from "@/hooks/useResource"
import { modelsResource, type Json } from "@/lib/client"
import type { Message, ToolCallRecord } from "@/lib/domain/types"
import { rememberLastModel, useUserSetting } from "@/lib/settings/userSettings"
import { MobileComposer } from "../MobileComposer"
import { AssistantMessage, ToolCallRow, UserMessage } from "../thread/transcriptParts"
import { ChatModelPicker } from "./ChatModelPicker"
import type { ChatSession } from "./useChatSession"

/** How close to the bottom (px) still counts as reading the newest message. */
const BOTTOM_SLACK_PX = 48

function isNearBottom(scroller: HTMLElement): boolean {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < BOTTOM_SLACK_PX
}

/** A tool call's result as text: its error, else its summary; absent while it runs. */
function toolOutput(call: ToolCallRecord): string | undefined {
  if (call.status === "running") return undefined
  return call.error ?? call.summary ?? ""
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
        <ToolCallRow
          key={call.id}
          name={call.name}
          // Tool arguments are the decoded JSON the model sent
          input={call.arguments as Json}
          output={toolOutput(call)}
          isError={call.status === "error"}
          isRunning={call.status === "running"}
        />
      ))}
      {(message.content || isStreaming) && <AssistantMessage text={message.content} streaming={isStreaming} />}
    </div>
  )
})

function ChatMessages({ messages, isStreaming }: { messages: Message[]; isStreaming: boolean }) {
  const scrollerRef = useRef<HTMLDivElement>(null)
  const isFollowingRef = useRef(true)

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (scroller && isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight
  }, [messages])

  return (
    <div
      ref={scrollerRef}
      onScroll={(event) => { isFollowingRef.current = isNearBottom(event.currentTarget) }}
      className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
    >
      <ol aria-label="Chat" className="flex flex-col gap-2 px-3 py-3">
        {messages.map((message, index) => (
          <li key={index}>
            <ChatMessageView message={message} isStreaming={isStreaming && index === messages.length - 1} />
          </li>
        ))}
      </ol>
    </div>
  )
}

export function ChatConversation({ session }: { session: ChatSession }) {
  const { chat, messages, isStreaming, error, send, interrupt } = session
  const catalog = useResourceOnMount(modelsResource)
  const [pickedModel, setPickedModel] = useState<string | null>(null)
  const [lastModel] = useUserSetting("last_model")
  const model = pickedModel ?? lastModel

  const sendWithModel = async (text: string) => {
    if (!model) throw new Error("Pick a model first")
    rememberLastModel(model)
    await send(text, model)
  }

  const stop = async () => {
    interrupt()
    return []
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ErrorText className="px-3 py-1">{error ?? catalog.error}</ErrorText>
      {!chat && !error && <p className="px-3 py-2 text-sm text-ink-faint">Loading…</p>}
      <ChatMessages messages={messages} isStreaming={isStreaming} />
      <MobileComposer
        isRunning={isStreaming}
        disabled={!chat}
        onSend={sendWithModel}
        onInterrupt={stop}
        controls={<ChatModelPicker catalog={catalog.value} current={model} onChange={setPickedModel} />}
      />
    </div>
  )
}
