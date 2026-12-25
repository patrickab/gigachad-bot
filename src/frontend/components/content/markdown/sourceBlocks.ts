// Top-level blocks and task items of a markdown source, as a markdown root renders them, and edits of one of them.
// - BlockLayer asks for the blocks on every hovered block, so those of the last source are kept: never mutate them
import remarkGfm from "remark-gfm"
import remarkMath from "remark-math"
import remarkParse from "remark-parse"
import { unified } from "unified"
import { normalizeMathDelimiters } from "@/components/content/markdown/math"

export interface SourceBlock { from: number; to: number; type: string }

const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath)
const TAG = /<(\/?)([a-z][\w-]*)\b[^>]*?(\/?)>/gi
const VOID_TAGS = new Set(["br", "hr", "img", "input", "wbr", "col", "source"])
const TAGS_BY_TYPE: Record<string, RegExp> = { heading: /^H[1-6]$/, list: /^[UO]L$/, thematicBreak: /^HR$/, blockquote: /^BLOCKQUOTE$/, paragraph: /^(P|IMG|SPAN|DIV)$/ }

/** How many HTML elements `html` leaves open. */
function openedTags(html: string): number {
  let depth = 0
  for (const [, closing, name, selfClosing] of html.matchAll(TAG)) {
    if (!VOID_TAGS.has(name.toLowerCase()) && !selfClosing) depth += closing ? -1 : 1
  }
  return depth
}

let lastParsed: { source: string; blocks: SourceBlock[] } | undefined

/** The blocks of `source` in order. An HTML element spread over blank lines (`<details>`) is one block with all it holds. */
export function sourceBlocks(source: string): SourceBlock[] {
  if (lastParsed?.source !== source) lastParsed = { source, blocks: parseBlocks(source) }
  return lastParsed.blocks
}

function parseBlocks(source: string): SourceBlock[] {
  // `\[…\]` math changes offsets when it is normalized: such a source has no exact positions
  if (normalizeMathDelimiters(source) !== source) return []
  const blocks: SourceBlock[] = []
  let depth = 0
  for (const node of parser.parse(source).children) {
    if (node.type === "definition") continue
    const from = node.position?.start.offset ?? 0
    const to = node.position?.end.offset ?? 0
    if (depth > 0) blocks[blocks.length - 1].to = to
    else blocks.push({ from, to, type: node.type })
    if (node.type === "html") depth = Math.max(0, depth + openedTags(node.value))
  }
  return blocks
}

/** The blocks of `source`, or null when they are not one to one what `elements` show. */
export function blocksShownBy(elements: readonly Element[], source: string): SourceBlock[] | null {
  const blocks = sourceBlocks(source)
  const matches = blocks.length === elements.length
    && blocks.every((block, index) => TAGS_BY_TYPE[block.type]?.test(elements[index].tagName) ?? true)
  return matches ? blocks : null
}

type Root = ReturnType<typeof parser.parse>

const TASK_MARKER = /^(?:[-*+]|\d+[.)])[\s>]+\[(?=[\sxX]\])/

/** Offset of the character between the brackets of each task item, in document order. -1 where it cannot be told. */
function taskMarks(source: string): number[] {
  const marks: number[] = []
  const visit = (node: Root | Root["children"][number]): void => {
    if (node.type === "listItem" && typeof node.checked === "boolean") {
      const start = node.position?.start.offset ?? 0
      const marker = TASK_MARKER.exec(source.slice(start))
      marks.push(marker ? start + marker[0].length : -1)
    }
    if ("children" in node) node.children.forEach(visit)
  }
  visit(parser.parse(source))
  return marks
}

/** `source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown. */
export function withTask(source: string, index: number, count: number, checked: boolean): string | null {
  const marks = taskMarks(source)
  const mark = marks[index] ?? -1
  if (marks.length !== count || mark < 0) return null
  return source.slice(0, mark) + (checked ? "x" : " ") + source.slice(mark + 1)
}

/** `source` with `block` replaced by `text`; an emptied block goes with the blank lines after it. */
export function withBlock(source: string, block: SourceBlock, text: string): string {
  if (text.trim() !== "") return source.slice(0, block.from) + text + source.slice(block.to)
  const after = source.slice(block.to).replace(/^\s*\n/, "").replace(/^\n+/, "")
  return after === "" ? source.slice(0, block.from).trimEnd() + (source.endsWith("\n") ? "\n" : "") : source.slice(0, block.from) + after
}
