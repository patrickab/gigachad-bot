// A tab's chat state (messages, streaming flag, usage) and the assistant reply streaming into it.
import { deactivateSentImages } from "@/features/chat/attachments"
import { createTokenPacer } from "@/features/chat/tokenPacer"
import { buildHistory, streamChatReply } from "@/lib/chatTurn"
import { createStore, type Store } from "@/lib/store"
import type { ChatRequest, Message, Usage } from "@/lib/domain/types"

export interface ChatState { messages: Message[]; isStreaming: boolean; usage: Usage }
export interface ChatSnapshot { messages: Message[]; usage: Usage }

/** A question appended to the chat together with its still empty answer. */
export interface AppendedPair {
  /**
   * Stream the reply into the answer and resolve to whether it completed; does nothing once the pair is no longer last.
   *
   * - `save` gets the chat before the reply starts, with the empty answer, and again when the answer ends, also a
   *   cancelled or failed one, unless the pair left the chat
   */
  send: (request: ChatRequest, save: (chat: ChatSnapshot) => void) => Promise<boolean>
  /** Take the pair out again; false when the chat no longer shows it. */
  remove: () => boolean
}

export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe"> {
  /** Returns the changed messages. */
  update: (change: (current: Message[]) => Message[]) => Message[]
  reset: (messages?: Message[], usage?: Usage) => void
  appendPair: (question: Message) => AppendedPair
  cancel: () => void
}

/** `messages` before the pair whose question is `user`; null when `user` is not there. */
export function messagesBefore(messages: Message[], user: Message): Message[] | null {
  const index = messages.indexOf(user)
  return index < 0 ? null : messages.slice(0, index)
}

const NO_USAGE: Usage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }

export function createChatStore(): ChatStore {
  const store = createStore<ChatState>({ messages: [], isStreaming: false, usage: NO_USAGE })
  let abort: (() => void) | null = null

  const update = (change: (current: Message[]) => Message[]) => {
    const messages = change(store.get().messages)
    if (messages === store.get().messages) return messages
    store.set({ ...store.get(), messages })
    return messages
  }
  const setUsage = (usage: Usage) => store.set({ ...store.get(), usage })
  const setStreaming = (isStreaming: boolean) => store.set({ ...store.get(), isStreaming })

  const streamReply = async (placeholder: Message, request: ChatRequest, save: (chat: ChatSnapshot) => void) => {
    // A stream writes its answer only while that answer is still in the chat: a reset, another chat loaded or the pair
    // removed leave the list alone. A save may put another device's turns behind it meanwhile.
    // `shown` is the copy of the accumulator last put into the list.
    let shown = placeholder
    if (store.get().messages.at(-1) !== shown) return false
    const answer: Message = { role: "assistant", content: "" }
    const history = buildHistory(store.get().messages.slice(0, -2))
    save({ messages: store.get().messages, usage: store.get().usage })
    setStreaming(true)
    const publish = () => {
      const index = store.get().messages.indexOf(shown)
      if (index < 0) return
      shown = { ...answer }
      update((current) => current.with(index, shown))
    }
    let completed = false
    let usage = store.get().usage
    let finalMessages: Message[] | null = null

    try {
      completed = await streamChatReply({ ...request, messages: history }, answer, {
        onAnswer: publish,
        onUsage: (streamedUsage) => {
          usage = streamedUsage
          setUsage(usage)
        },
        onAbortable: (streamAbort) => { abort = streamAbort },
        // Answer text is paced, everything else lands as it arrives.
        createTextSink: createTokenPacer,
      })
    } finally {
      publish()
      if (store.get().messages.includes(shown)) {
        // The history carries text only: after a reply that did not complete, the next send has to bring the images again
        const answeredImages = completed ? request.img_paths : []
        finalMessages = update((current) => deactivateSentImages(current, answeredImages))
      }
      setStreaming(false)
      abort = null
    }

    if (!finalMessages) return false
    save({ messages: finalMessages, usage })
    return completed
  }

  const appendPair: ChatStore["appendPair"] = (question) => {
    const placeholder: Message = { role: "assistant", content: "" }
    update((current) => [...current, question, placeholder])
    return {
      send: (request, save) => streamReply(placeholder, request, save),
      remove: () => {
        const answerIndex = store.get().messages.indexOf(placeholder)
        if (answerIndex < 0) return false
        update((current) => current.filter((_, index) => index !== answerIndex && index !== answerIndex - 1))
        return true
      },
    }
  }

  return {
    get: store.get,
    subscribe: store.subscribe,
    update,
    reset: (messages = [], usage = NO_USAGE) => store.set({ ...store.get(), messages, usage }),
    appendPair,
    cancel: () => {
      abort?.()
      setStreaming(false)
    },
  }
}
