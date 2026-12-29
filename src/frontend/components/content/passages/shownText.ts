// The text a container shows, without the interface inside it, and the way between its offsets and DOM ranges.

/** Interface inside the content, and the hidden second copy KaTeX makes of a formula. */
const NOT_TEXT = "button, style, script, svg, nav, .sr-only, .katex-mathml, .gc-markdown-gutter, .gc-markdown-block-editor, [data-passage-ui]"

/** `node` itself, or the element around a text. */
export const elementOf = (node: Node) => node instanceof Element ? node : node.parentElement

interface ShownNode { node: Text; from: number }
export interface ShownText { text: string; nodes: ShownNode[] }

export function shownText(root: HTMLElement): ShownText {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, (node) => {
    if (node instanceof Element) return node.matches(NOT_TEXT) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_SKIP
    return NodeFilter.FILTER_ACCEPT
  })
  const nodes: ShownNode[] = []
  let text = ""
  while (walker.nextNode()) {
    const node = walker.currentNode as Text
    nodes.push({ node, from: text.length })
    text += node.data
  }
  return { text, nodes }
}

/** The offsets `range` covers, without white space at its ends; null when it covers no text. */
export function offsetsOf({ text, nodes }: ShownText, range: Range): { from: number; to: number } | null {
  let from: number | null = null
  let to = 0
  for (const { node, from: start } of nodes) {
    if (!range.intersectsNode(node)) continue
    const first = node === range.startContainer ? range.startOffset : 0
    const last = node === range.endContainer ? range.endOffset : node.length
    if (last <= first) continue
    from ??= start + first
    to = start + last
  }
  if (from === null) return null
  const selected = text.slice(from, to)
  if (selected.trim() === "") return null
  return { from: from + selected.length - selected.trimStart().length, to: to - (selected.length - selected.trimEnd().length) }
}

export function rangeAt({ nodes }: ShownText, from: number, to: number): Range | null {
  const first = nodes.findLast((entry) => entry.from <= from)
  const last = nodes.findLast((entry) => entry.from < to)
  if (!first || !last) return null
  const range = document.createRange()
  range.setStart(first.node, Math.min(from - first.from, first.node.length))
  range.setEnd(last.node, Math.min(to - last.from, last.node.length))
  return range
}

const WORDS = new Intl.Segmenter(undefined, { granularity: "word" })

/** The word of `node` that `offset` lies within, null at a word's edge and outside of words. */
function wordAround(node: Node, offset: number): { from: number; to: number } | null {
  if (!(node instanceof Text)) return null
  const word = WORDS.segment(node.data).containing(offset)
  return word?.isWordLike && word.index < offset ? { from: word.index, to: word.index + word.segment.length } : null
}

/** `range` with the words it begins and ends in taken whole. */
export function wholeWords(range: Range): Range {
  const whole = range.cloneRange()
  const first = wordAround(range.startContainer, range.startOffset)
  const last = wordAround(range.endContainer, range.endOffset)
  if (first) whole.setStart(range.startContainer, first.from)
  if (last) whole.setEnd(range.endContainer, last.to)
  return whole
}
