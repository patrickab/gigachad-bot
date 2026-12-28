// Groups a chat's messages into question and answer pairs with stable keys.
import type { Message } from "@/lib/domain/types"

/** One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. */
export interface Pair {
  user: Message
  assistant: Message
  /** Message index of `user`. */
  globalIndex: number
  /** Position among the pairs. */
  qaIndex: number
}

/** A missing assistant reply is padded with an empty one. */
export function pairMessages(messages: Message[]): Pair[] {
  const pairs: Pair[] = []
  for (let i = 0; i < messages.length; i += 2) {
    if (messages[i]?.role !== "user") continue
    pairs.push({ user: messages[i], assistant: messages[i + 1] ?? { role: "assistant", content: "" }, globalIndex: i, qaIndex: pairs.length })
  }
  return pairs
}

/** `keys` has one per pair; the whole object is passed back for the next message list. */
export interface PairKeys {
  keys: string[]
  byMessage: ReadonlyMap<Message, string>
  next: number
}

/** A key per pair that survives the delete of an earlier pair and the replacement of one of its two messages. */
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys {
  const byMessage = new Map<Message, string>()
  const used = new Set<string>()
  let next = previous?.next ?? 0
  const keys = pairs.map(({ user, assistant }) => {
    let key = previous?.byMessage.get(user) ?? previous?.byMessage.get(assistant)
    if (key === undefined || used.has(key)) key = `pair-${next++}`
    used.add(key)
    byMessage.set(user, key)
    byMessage.set(assistant, key)
    return key
  })
  return { keys, byMessage, next }
}
