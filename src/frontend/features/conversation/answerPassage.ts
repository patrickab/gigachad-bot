// The selected passage of an answer in a conversation, for `PassageComments`: Markdown, with formulas and code as their source.
import { fenceCode } from "@gigachad/chat-ui"
import { selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"
import type { Passage } from "@/components/content/PassageComments"
import { lastLineBounds } from "@/hooks/useSelectionAction"

const ANSWER = '.gc-turn-region[data-role="answer"]'
const LABEL_CHARS = 40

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

/** The selection when it lies in one answer; a triple click's range may end at the start of whatever follows it. */
export function readAnswerPassage(root: HTMLElement): Passage | null {
  const selection = window.getSelection()
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) return null
  const range = selection.getRangeAt(0)
  const answer = elementOf(range.startContainer)?.closest<HTMLElement>(ANSWER)
  if (!answer || !root.contains(answer)) return null
  if (!answer.contains(range.endContainer)) {
    const beyond = range.cloneRange()
    beyond.setStartAfter(answer)
    if (beyond.toString().trim()) return null
  }
  const text = selectedCode(range) ?? selectionToMarkdown(selection, answer)
  return text ? { text, source: "your reply", bounds: lastLineBounds(range) } : null
}

/** A comment's name on its composer chip. */
export function commentLabel(note: string): string {
  const line = note.split("\n", 1)[0]
  return line.length > LABEL_CHARS ? `${line.slice(0, LABEL_CHARS)}…` : line
}
