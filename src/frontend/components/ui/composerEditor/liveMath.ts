// Composer live math: `$…$` and `$$…$$` render with KaTeX in place while no cursor or selection touches them,
// and show their source while one does (Obsidian-style live preview). Rendering never changes the document.
// - Which `$` open and close inline math is the message renderer's Pandoc rule (`singleDollarEnd` in
//   components/content/markdown/math.ts), kept here as an own copy: change both together
// - Inline code and code fences (from the markdown syntax tree) are never math: assumes the markdown language
// - Decorations come from a state field, not a view plugin: replace decorations that span line breaks must come from a state field
// - Standalone extension; ComposerEditor wires it in next to markdownEditing() and composerHighlighting()
import { syntaxTree } from "@codemirror/language"
import { type EditorState, type Extension, RangeSetBuilder, StateField } from "@codemirror/state"
import { Decoration, type DecorationSet, EditorView, WidgetType } from "@codemirror/view"
import katex from "katex"

/** Markdown syntax nodes whose text is code, never math. */
const CODE_NODE_NAMES = new Set(["InlineCode", "FencedCode", "CodeBlock"])
const DISPLAY_DELIMITER = "$$"

interface MathRange {
  from: number
  to: number
  tex: string
  isDisplay: boolean
}

const isSpace = (character: string | undefined) => character === undefined || /\s/.test(character)

/** Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. */
function singleDollarEnd(text: string, open: number): number {
  if (isSpace(text[open + 1])) return -1
  for (let index = open + 1; index < text.length; index++) {
    const character = text[index]
    if (character === "\\") index++
    else if (character === "\n" && text[index + 1] === "\n") return -1
    else if (character === "$" && !isSpace(text[index - 1]) && !/\d/.test(text[index + 1] ?? "")) return index
  }
  return -1
}

/** Math ranges of `text`, a stretch of the document without code, offset by `start`. */
function mathRangesOfText(text: string, start: number): MathRange[] {
  const ranges: MathRange[] = []
  let index = 0
  while (index < text.length) {
    const character = text[index]
    if (character === "\\") {
      index += 2
    } else if (character !== "$") {
      index++
    } else if (text.startsWith(DISPLAY_DELIMITER, index)) {
      const texStart = index + DISPLAY_DELIMITER.length
      const close = text.indexOf(DISPLAY_DELIMITER, texStart)
      const tex = close === -1 ? "" : text.slice(texStart, close)
      if (tex.trim() === "") {
        index = texStart
        continue
      }
      const end = close + DISPLAY_DELIMITER.length
      ranges.push({ from: start + index, to: start + end, tex, isDisplay: true })
      index = end
    } else {
      const close = singleDollarEnd(text, index)
      if (close === -1) {
        index++
        continue
      }
      ranges.push({ from: start + index, to: start + close + 1, tex: text.slice(index + 1, close), isDisplay: false })
      index = close + 1
    }
  }
  return ranges
}

/** Document ranges of inline code and code fences, in document order. */
function codeRanges(state: EditorState): { from: number; to: number }[] {
  const ranges: { from: number; to: number }[] = []
  syntaxTree(state).iterate({
    enter: (node) => {
      if (!CODE_NODE_NAMES.has(node.name)) return
      ranges.push({ from: node.from, to: node.to })
      return false
    },
  })
  return ranges
}

/** Every math range of the document, outside code. */
function mathRanges(state: EditorState): MathRange[] {
  const ranges: MathRange[] = []
  let textStart = 0
  for (const code of [...codeRanges(state), { from: state.doc.length, to: state.doc.length }]) {
    ranges.push(...mathRangesOfText(state.sliceDoc(textStart, code.from), textStart))
    textStart = code.to
  }
  return ranges
}

class MathWidget extends WidgetType {
  constructor(readonly tex: string, readonly isDisplay: boolean) {
    super()
  }

  eq(other: MathWidget): boolean {
    return other.tex === this.tex && other.isDisplay === this.isDisplay
  }

  toDOM(): HTMLElement {
    const element = document.createElement("span")
    element.className = this.isDisplay ? "cm-liveMath cm-liveMath-display" : "cm-liveMath"
    katex.render(this.tex, element, { throwOnError: false, displayMode: this.isDisplay })
    return element
  }

  /** Let the editor handle clicks, so a click puts the cursor at the math and reveals its source. */
  ignoreEvent(): boolean {
    return false
  }
}

function isTouchedBySelection(state: EditorState, range: MathRange): boolean {
  return state.selection.ranges.some((selection) => selection.from <= range.to && selection.to >= range.from)
}

function renderedMath(state: EditorState): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>()
  for (const range of mathRanges(state)) {
    if (isTouchedBySelection(state, range)) continue
    builder.add(range.from, range.to, Decoration.replace({ widget: new MathWidget(range.tex, range.isDisplay) }))
  }
  return builder.finish()
}

const renderedMathField = StateField.define<DecorationSet>({
  create: renderedMath,
  update(decorations, transaction) {
    const isTreeChanged = syntaxTree(transaction.startState) !== syntaxTree(transaction.state)
    const isRecomputeNeeded = transaction.docChanged || transaction.selection !== undefined || isTreeChanged
    return isRecomputeNeeded ? renderedMath(transaction.state) : decorations
  },
  provide: (field) => EditorView.decorations.from(field),
})

const liveMathTheme = EditorView.baseTheme({
  ".cm-liveMath": { cursor: "text" },
  ".cm-liveMath .katex": { fontSize: "1.05em", color: "inherit" },
  ".cm-liveMath-display": { display: "block", maxWidth: "100%" },
  ".cm-liveMath-display .katex-display": { margin: "0.25em 0", overflowX: "auto", overflowY: "hidden" },
})

/** Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it. */
export function liveMath(): Extension {
  return [renderedMathField, liveMathTheme]
}
