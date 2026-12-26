// Composer live math: `$…$` and `$$…$$` render with KaTeX in place while no cursor or selection touches them,
// and show their LaTeX source, coloured, while one does (Obsidian-style live preview). Rendering never changes the document.
// - Which `$` open and close inline math is the message renderer's rule (`singleDollarEnd` in
//   components/content/markdown/math.ts), so the draft shows the formulas the sent message will
// - Inline code and code fences (from the markdown syntax tree) are never math: assumes the markdown language
// - Decorations come from a state field, not a view plugin: replace decorations that span line breaks must come from a state field
// - Standalone extension; markdownDraft.ts wires it in next to markdownEditing() and composerHighlighting()
import { syntaxTree } from "@codemirror/language"
import { type EditorState, type Extension, RangeSetBuilder, StateField } from "@codemirror/state"
import { Decoration, type DecorationSet, EditorView, WidgetType } from "@codemirror/view"
import { formulaSource, katexIfLoaded, loadKatex } from "@/components/content/markdown/katex"
import { singleDollarEnd } from "@/components/content/markdown/math"

/** Markdown syntax nodes whose text is code, never math. */
const CODE_NODE_NAMES = new Set(["InlineCode", "FencedCode", "CodeBlock"])
const DISPLAY_DELIMITER = "$$"

export interface MathRange {
  from: number
  to: number
  tex: string
  isDisplay: boolean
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
export function mathRanges(state: EditorState): MathRange[] {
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

  toDOM(view: EditorView): HTMLElement {
    const element = document.createElement("span")
    element.className = this.isDisplay ? "cm-liveMath cm-liveMath-display" : "cm-liveMath"
    const katex = katexIfLoaded()
    const draw = (loaded: NonNullable<typeof katex>) => loaded.render(this.tex, element, { throwOnError: false, displayMode: this.isDisplay })
    if (katex) {
      draw(katex)
    } else {
      element.textContent = formulaSource(this.tex, this.isDisplay)
      loadKatex().then((loaded) => { draw(loaded); view.requestMeasure() }, () => {})
    }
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

/** The parts of LaTeX that get a colour, one group for each of `TEX_MARKS`. */
const TEX_TOKEN = /((?<!\\)%.*)|(\\(?:[a-zA-Z]+\*?|[^a-zA-Z]))|(\d+(?:\.\d+)?)|([{}[\]()^_&=+\-*/<>|,])/g
const texMark = (name: string) => Decoration.mark({ class: `cm-tex cm-tex-${name}` })
const TEX_MARKS = [texMark("comment"), texMark("command"), texMark("number"), texMark("sign")]
const TEX_TEXT = texMark("text")
const TEX_DELIMITER = texMark("delimiter")

/** Colour the source of the formula at `range`. */
function addTexMarks(builder: RangeSetBuilder<Decoration>, { from, to, tex, isDisplay }: MathRange) {
  const texFrom = from + (isDisplay ? DISPLAY_DELIMITER.length : 1)
  const texTo = texFrom + tex.length
  builder.add(from, texFrom, TEX_DELIMITER)
  let textFrom = texFrom
  for (const match of tex.matchAll(TEX_TOKEN)) {
    const start = texFrom + match.index
    const end = start + match[0].length
    const mark = TEX_MARKS.find((_, group) => match[group + 1] !== undefined)
    if (!mark) continue
    if (start > textFrom) builder.add(textFrom, start, TEX_TEXT)
    builder.add(start, end, mark)
    textFrom = end
  }
  if (texTo > textFrom) builder.add(textFrom, texTo, TEX_TEXT)
  builder.add(texTo, to, TEX_DELIMITER)
}

function renderedMath(state: EditorState): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>()
  for (const range of mathRanges(state)) {
    if (isTouchedBySelection(state, range)) addTexMarks(builder, range)
    else builder.add(range.from, range.to, Decoration.replace({ widget: new MathWidget(range.tex, range.isDisplay) }))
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

/** A colour for LaTeX, also over what the markdown highlighting makes of `_` and `*` inside a formula. */
const texColor = (color: string) => ({ color, fontStyle: "normal", fontWeight: "inherit" })

const liveMathTheme = EditorView.baseTheme({
  ".cm-tex": { fontFamily: "var(--font-mono), ui-monospace, monospace", fontSize: "0.92em" },
  ".cm-tex-text, .cm-tex-text *": texColor("var(--ink)"),
  ".cm-tex-delimiter, .cm-tex-delimiter *": texColor("var(--ink-subtle)"),
  ".cm-tex-command, .cm-tex-command *": texColor("var(--nb-syn-keyword, var(--ink))"),
  ".cm-tex-number, .cm-tex-number *": texColor("var(--nb-syn-constant, var(--ink))"),
  ".cm-tex-sign, .cm-tex-sign *": texColor("var(--nb-syn-punctuation, var(--ink-muted))"),
  ".cm-tex-comment, .cm-tex-comment *": texColor("var(--nb-syn-comment, var(--ink-subtle))"),
  ".cm-liveMath": { cursor: "text" },
  ".cm-liveMath .katex": { fontSize: "1.05em", color: "inherit" },
  ".cm-liveMath-display": { display: "block", maxWidth: "100%" },
  ".cm-liveMath-display .katex-display": { margin: "0.25em 0", overflowX: "auto", overflowY: "hidden" },
})

/** Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it, else show its coloured LaTeX. */
export function liveMath(): Extension {
  return [renderedMathField, liveMathTheme]
}
