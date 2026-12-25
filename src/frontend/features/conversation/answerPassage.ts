// The selected passage of an answer in a conversation, for `Passages`: Markdown, with formulas and code as their source.
import { fenceCode } from "@gigachad/chat-ui"
import { selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"
import type { ReadPassage } from "@/components/content/passages/Passages"

const ANSWER = '.gc-turn-region[data-role="answer"]'
/** Every answer of a conversation is one document: the agent wrote them and finds the quote. */
const REPLY = { key: "reply", name: "your reply", isReadable: false }

const elementOf = (node: Node) => node instanceof Element ? node : node.parentElement

/** A selection inside one code block as fenced code with its line breaks, null for any other. */
function selectedCode(range: Range): string | null {
  const block = elementOf(range.commonAncestorContainer)?.closest<HTMLElement>("[data-code-language]")
  const code = block?.querySelector("pre")
  if (!block || !code) return null
  const selected = range.cloneRange()
  // Begun or ended on the block's header
  if (!code.contains(range.startContainer)) selected.setStart(code, 0)
  if (!code.contains(range.endContainer)) selected.setEnd(code, code.childNodes.length)
  const text = selected.toString()
  return text.trim() ? fenceCode(block.dataset.codeLanguage ?? "", text) : null
}

/** `range`, the current selection, when it lies in one answer; a triple click's range may end at the start of whatever follows it. */
export function readAnswerPassage(range: Range): ReadPassage | null {
  const selection = window.getSelection()
  const answer = elementOf(range.startContainer)?.closest<HTMLElement>(ANSWER)
  if (!answer || !selection) return null
  if (!answer.contains(range.endContainer)) {
    const beyond = range.cloneRange()
    beyond.setStartAfter(answer)
    if (beyond.toString().trim()) return null
  }
  const text = selectedCode(range) ?? selectionToMarkdown(selection, answer)
  return text ? { text, document: REPLY } : null
}
