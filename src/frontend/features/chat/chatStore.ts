// A tab's chat state (messages, streaming flag, usage) and the one assistant reply streaming into it at a time.
// - History building and the stream fold live in `lib/chatTurn.ts`, shared with the phone; streamed tokens are paced here
//   by `tokenPacer.ts`
import { deactivateSentImages } from "@/features/chat/attachments"
import { createTokenPacer } from "@/features/chat/tokenPacer"
import { buildHistory, streamChatReply } from "@/lib/chatTurn"
import { createStore, type Store } from "@/lib/store"
import type { ChatRequest, Message, Usage } from "@/lib/domain/types"

export interface ChatState { messages: Message[]; isStreaming: boolean; usage: Usage }
export interface ChatStreamCompletion { messages: Message[]; usage: Usage }

export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe"> {
  /** Replace the messages by `change(current)` at once: the next `get()`, and a `send` right after, see them. Returns them. */
  update: (change: (current: Message[]) => Message[]) => Message[]
  /** Replace messages and usage in one change, by an empty chat unless given. */
  reset: (messages?: Message[], usage?: Usage) => void
  /**
   * Stream one reply into `placeholder`, the empty answer the caller appended after its question. Resolves to null when
   * `placeholder` is not the last message, or when cancelled, failed or not completed.
   *
   * - `onUnfinished` gets the chat with what arrived of a cancelled or failed reply, unless the chat was replaced meanwhile
   */
  send: (req: ChatRequest, placeholder: Message, onUnfinished?: (partial: ChatStreamCompletion) => void) => Promise<ChatStreamCompletion | null>
  cancel: () => void
}

/** `messages` before the pair whose question is `user`; null when `user` is not there. */
export function messagesBefore(messages: Message[], user: Message): Message[] | null {
  const index = messages.indexOf(user)
  return index < 0 ? null : messages.slice(0, index)
}

const NO_USAGE: Usage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }

/** A chat's messages and usage, and the one assistant reply streaming into them at a time. */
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

  const send: ChatStore["send"] = async (req, placeholder, onUnfinished) => {
    // A stream writes its answer only while that answer is still the chat's last message: a reset, another chat loaded
    // or the pair removed leave the list alone. `shown` is the copy of the accumulator last put into the list.
    let shown = placeholder
    if (store.get().messages.at(-1) !== shown) return null
    const answer: Message = { role: "assistant", content: "" }
    const history = buildHistory(store.get().messages.slice(0, -2))
    setStreaming(true)
    const publish = () => {
      if (store.get().messages.at(-1) !== shown) return
      shown = { ...answer }
      update((current) => [...current.slice(0, -1), shown])
    }
    let completed = false
    let usage = store.get().usage
    let finalMessages: Message[] | null = null

    try {
      completed = await streamChatReply({ ...req, messages: history }, answer, {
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
      if (store.get().messages.at(-1) === shown) {
        finalMessages = update((current) => deactivateSentImages([...current.slice(0, -1), { ...answer }], req.img_paths))
      }
      setStreaming(false)
      abort = null
    }

    if (!finalMessages) return null
    const reply = { messages: finalMessages, usage }
    if (completed) return reply
    onUnfinished?.(reply)
    return null
  }

  return {
    get: store.get,
    subscribe: store.subscribe,
    update,
    reset: (messages = [], usage = NO_USAGE) => store.set({ ...store.get(), messages, usage }),
    send,
    cancel: () => {
      abort?.()
      setStreaming(false)
    },
  }
}
