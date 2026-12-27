// What the performance records learn from a conversation in front (`@/lib/perf`): its surface, whether an answer streams, and when a
// sent message and the first output of its answer are painted. Used by the chat (`ChatContainer`) and agent threads (`ThreadView`).
// - The sending view calls `SendWatch.start` as it sends: only messages newer than those shown then count as the sent one and its answer
// - Only the frontmost tab reports. A wait ends unrecorded when its view leaves the front or the message's turn ends without output
// - A turn that ends before the message was read is an earlier one: a queued follow-up goes on waiting
"use client"

import { useEffect, useState } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { cancelInteraction, interactionPainted, setStreaming, showSurface, type Surface } from "@/lib/perf"

/** Tells one message of the user from the next. */
type MessageKey = string | number | null

interface ConversationState {
  /** The user's newest message on display, also one the agent has not read yet. */
  ownMessage: MessageKey
  /** The user's newest message in the conversation itself, which the next output answers. */
  question: MessageKey
  isTurnRunning: boolean
  /** The model gave text, reasoning or a tool call after `question`. */
  hasOutput: boolean
}

export interface ConversationRecording extends ConversationState {
  /** Null while another part of the page reports what is in front. */
  surface: Surface | null
  /** Left out while the conversation is not loaded. */
  messageCount?: number
  /** An answer is being written right now. */
  isStreaming: boolean
}

/** A view's wait for the message it sent and for its answer, on behalf of the running `send`. */
export interface SendWatch {
  /** Wait for the message being sent now. */
  start: () => void
  /** Give up the wait: the message was refused, taken back or none, or nobody looks any more. */
  end: () => void
  /** Take what the view shows now, and record what of it was waited for while it is in front. */
  update: (state: ConversationState, isInFront: boolean, messageCount?: number) => void
}

function createSendWatch(): SendWatch {
  let shown: ConversationState = { ownMessage: null, question: null, isTurnRunning: false, hasOutput: false }
  let shownAtSend: ConversationState | null = null
  const end = () => {
    if (!shownAtSend) return
    shownAtSend = null
    cancelInteraction("send")
  }
  return {
    start: () => { shownAtSend = shown },
    end,
    update: (state, isInFront, messageCount) => {
      const hasTurnEnded = shown.isTurnRunning && !state.isTurnRunning
      shown = state
      if (!isInFront || !shownAtSend) return
      if (state.ownMessage !== shownAtSend.ownMessage) interactionPainted("send", "own_message", { count: messageCount })
      const isRead = state.question !== shownAtSend.question
      if (isRead && state.hasOutput) interactionPainted("send", "first_output", { count: messageCount })
      else if (isRead && hasTurnEnded) end()
    },
  }
}

export function useSendWatch(): SendWatch {
  return useState(createSendWatch)[0]
}

/** Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for. */
export function useConversationRecording(watch: SendWatch, {
  surface, messageCount, isStreaming, isTurnRunning, ownMessage, question, hasOutput,
}: ConversationRecording): void {
  const isInFront = useTabActive()
  useEffect(() => isInFront && surface ? showSurface(surface, messageCount) : undefined, [isInFront, surface, messageCount])

  useEffect(() => {
    if (!isInFront || !isStreaming) return
    setStreaming(true)
    return () => setStreaming(false)
  }, [isInFront, isStreaming])

  useEffect(() => {
    watch.update({ ownMessage, question, isTurnRunning, hasOutput }, isInFront, messageCount)
  }, [watch, isInFront, ownMessage, question, isTurnRunning, hasOutput, messageCount])

  useEffect(() => isInFront ? watch.end : undefined, [watch, isInFront])
}
