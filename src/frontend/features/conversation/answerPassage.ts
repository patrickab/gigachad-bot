// The selected passage of an answer in a conversation, for `Passages`.
import { elementOf, passageText } from "@/components/content/passages/passageText"
import type { ReadPassage } from "@/components/content/passages/Passages"

const ANSWER = '.gc-turn-region[data-role="answer"]'
/** Every answer of a conversation is one document: the agent wrote them and finds the quote. */
export const REPLY = { key: "reply", name: "your reply", isReadable: false }

/** `range`, the current selection, when it lies in one answer. */
export function readAnswerPassage(range: Range): ReadPassage | null {
  const answer = elementOf(range.startContainer)?.closest<HTMLElement>(ANSWER)
  const text = answer ? passageText(range, answer) : null
  return text ? { text, document: REPLY } : null
}
