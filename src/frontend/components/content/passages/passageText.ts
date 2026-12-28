// The selected passage of rendered Markdown as the agent reads it: Markdown, with formulas and code as their source.
import { fenceCode } from "@gigachad/chat-ui"
import { selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"

export const elementOf = (node: Node) => node instanceof Element ? node : node.parentElement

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

/** The Markdown of `range`, the current selection, null when it reaches out of `container`. */
export function passageText(range: Range, container: HTMLElement): string | null {
  const selection = window.getSelection()
  if (!selection || !container.contains(range.startContainer)) return null
  if (!container.contains(range.endContainer)) {
    // A triple click's range may end at the start of whatever follows the container
    const beyond = range.cloneRange()
    beyond.setStartAfter(container)
    if (beyond.toString().trim()) return null
  }
  return selectedCode(range) ?? (selectionToMarkdown(selection, container) || null)
}
