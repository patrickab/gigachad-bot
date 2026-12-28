// Live math for a markdown editor: `$…$` and `$$…$$` outside of code show as rendered formulas, and as coloured LaTeX
// source while the cursor or a selection touches them. The text itself never changes.
import { syntaxTree } from "@codemirror/language"
import { type EditorState, type Extension, RangeSetBuilder, StateField } from "@codemirror/state"
import { Decoration, type DecorationSet, EditorView, WidgetType } from "@codemirror/view"
import { formulaSource, katexIfLoaded, loadKatex } from "@/components/content/markdown/katex"
import { singleDollarEnd } from "@/components/content/markdown/math"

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

/** The formulas outside of code, in document order. */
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

  /** False hands clicks to the editor, so one on a formula reveals its source. */
  ignoreEvent(): boolean {
    return false
  }
}

function isTouchedBySelection(state: EditorState, range: MathRange): boolean {
  return state.selection.ranges.some((selection) => selection.from <= range.to && selection.to >= range.from)
}

/** One group for each of `TEX_MARKS`, in their order. */
const TEX_TOKEN = /((?<!\\)%.*)|(\\(?:[a-zA-Z]+\*?|[^a-zA-Z]))|(\d+(?:\.\d+)?)|([{}[\]()^_&=+\-*/<>|,])/g
const texMark = (name: string) => Decoration.mark({ class: `cm-tex cm-tex-${name}` })
const TEX_MARKS = [texMark("comment"), texMark("command"), texMark("number"), texMark("sign")]
const TEX_TEXT = texMark("text")
const TEX_DELIMITER = texMark("delimiter")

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

// A state field, not a view plugin: CodeMirror takes replacements across line breaks only from a field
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

/** Needs a markdown language in the editor. */
export function liveMath(): Extension {
  return [renderedMathField, liveMathTheme]
}
