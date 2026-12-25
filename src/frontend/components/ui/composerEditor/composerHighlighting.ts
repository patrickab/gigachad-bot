/**
 * Composer highlighting: colours the markdown draft as typed and marks skill, command and mention tokens.
 *
 * - Requires the markdown language in the editor (`@codemirror/lang-markdown`); nested fence languages get the code colours
 * - Tokens start at the text start or after whitespace and never sit inside inline code or code fences
 *   - `$<name>` opening the draft, with `skill:<name>` in `composerCommandNames`, and `/skill:<name>`: skill token, lucide lightbulb in the accent colour (`--md-link`)
 *   - `/<name>` with `<name>` in `composerCommandNames`: command token
 *   - `@<path>`: mention token, ends before whitespace or the next `@`
 * - `composerCommandNames` changes at runtime (Pi loads its commands after the editor starts): tokens recompute on reconfiguration
 * - Scans the whole draft on every change: a composer draft stays small
 * - List lines (`- `, `* `, `<n>. ` items and their wrapped lines) sit slightly indented, so a list stands apart from prose
 * - Colours: app tokens (`--ink*`) and scheme colours (`--md-*`, `--nb-syn-*` from chat-ui `scheme.css`), light and dark alike
 */
import { HighlightStyle, syntaxHighlighting, syntaxTree } from "@codemirror/language"
import { type EditorState, type Extension, Facet, type Range } from "@codemirror/state"
import { Decoration, type DecorationSet, EditorView, ViewPlugin, type ViewUpdate, WidgetType } from "@codemirror/view"
import { tags as t } from "@lezer/highlight"

export const composerCommandNames = Facet.define<readonly string[], readonly string[]>({
  combine: (inputs) => inputs.flat(),
  compare: (previous, next) => previous.length === next.length && previous.every((name, index) => name === next[index]),
})

const ACCENT = "var(--md-link, var(--ink))"
const CODE_COLOR = "color-mix(in oklab, var(--md-raw, var(--ink)) 80%, var(--ink))"

const markdownStyle = HighlightStyle.define([
  { tag: t.monospace, color: CODE_COLOR, fontFamily: "var(--font-mono), ui-monospace, monospace" },
  { tag: [t.heading, t.heading1, t.heading2, t.heading3, t.heading4, t.heading5, t.heading6], color: "var(--md-strong, var(--ink))", fontWeight: "600" },
  { tag: t.strong, color: "var(--md-strong, var(--ink))", fontWeight: "600" },
  { tag: t.emphasis, fontStyle: "italic" },
  { tag: t.processingInstruction, color: "var(--ink-subtle)" },
  { tag: t.labelName, color: "var(--md-link-url, var(--ink-subtle))" },
  { tag: [t.link, t.url], color: ACCENT },
  { tag: t.quote, color: "var(--md-quote, var(--ink-muted))" },
  // Nested fence languages: the notebook's code roles, same scheme
  { tag: t.keyword, color: "var(--nb-syn-keyword, var(--ink))" },
  { tag: [t.string, t.special(t.string)], color: "var(--nb-syn-string, var(--ink))" },
  { tag: [t.comment, t.lineComment, t.blockComment], color: "var(--nb-syn-comment, var(--ink-subtle))" },
  { tag: [t.number, t.bool, t.null, t.atom], color: "var(--nb-syn-constant, var(--ink))" },
  { tag: [t.function(t.variableName), t.function(t.propertyName)], color: "var(--nb-syn-function, var(--ink))" },
  { tag: [t.typeName, t.className], color: "var(--nb-syn-type, var(--ink))" },
  { tag: [t.punctuation, t.operator], color: "var(--nb-syn-punctuation, var(--ink-muted))" },
])

const tokenTheme = EditorView.baseTheme({
  ".cm-composer-skill": { color: ACCENT },
  ".cm-composer-skill-icon": { color: ACCENT, display: "inline-block", width: "0.9em", height: "0.9em", marginRight: "0.15em", verticalAlign: "-0.1em" },
  ".cm-composer-command": { color: "var(--ink)", fontWeight: "600" },
  ".cm-line.cm-composer-list-line": { paddingLeft: "0.75em" },
  ".cm-composer-mention": {
    color: "color-mix(in oklab, var(--md-link, var(--ink)) 80%, var(--ink))",
    textDecoration: "underline",
    textDecorationColor: "color-mix(in oklab, var(--md-link-url, var(--divider-strong)) 60%, transparent)",
    textUnderlineOffset: "2px",
  },
})

type TokenKind = "skill" | "command" | "mention"

/** A whitespace-delimited word (trailing punctuation is not part of the token) that opens with `/`, `$` or `@`, at the line start or after whitespace. */
const CANDIDATE = /(?<=^|\s)[/$@]\S+/g
const SKILL_PREFIX = "/skill:"
const TRAILING_PUNCTUATION = /[.,;!?)\]]+$/
const MENTION = /^@[^\s@]+/
const CODE_NODES = new Set(["InlineCode", "FencedCode", "CodeBlock"])

function tokenKind(candidate: string, isAtStart: boolean, commandNames: readonly string[]): { kind: TokenKind; length: number } | null {
  const word = candidate.replace(TRAILING_PUNCTUATION, "")
  if (word.startsWith(SKILL_PREFIX) && word.length > SKILL_PREFIX.length) return { kind: "skill", length: word.length }
  if (word.startsWith("$")) return isAtStart && commandNames.includes(`skill:${word.slice(1)}`) ? { kind: "skill", length: word.length } : null
  if (word.startsWith("/")) return commandNames.includes(word.slice(1)) ? { kind: "command", length: word.length } : null
  const mention = MENTION.exec(word)
  return mention ? { kind: "mention", length: mention[0].length } : null
}

function codeRanges(state: EditorState): { from: number; to: number }[] {
  const ranges: { from: number; to: number }[] = []
  syntaxTree(state).iterate({
    enter: (node) => {
      if (!CODE_NODES.has(node.name)) return undefined
      ranges.push({ from: node.from, to: node.to })
      return false
    },
  })
  return ranges
}

/** lucide `lightbulb` (ISC licence), lucide-react exposes only React components and the token renders outside React. */
const LIGHTBULB_PATHS = [
  "M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5",
  "M9 18h6",
  "M10 22h4",
]
const SVG_NAMESPACE = "http://www.w3.org/2000/svg"

class LightbulbWidget extends WidgetType {
  eq(): boolean {
    return true
  }

  toDOM(): HTMLElement {
    const icon = document.createElement("span")
    icon.className = "cm-composer-skill-icon"
    const svg = document.createElementNS(SVG_NAMESPACE, "svg")
    const attributes = {
      viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "2",
      "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true", width: "100%", height: "100%",
    }
    for (const [name, value] of Object.entries(attributes)) svg.setAttribute(name, value)
    for (const pathData of LIGHTBULB_PATHS) {
      const path = document.createElementNS(SVG_NAMESPACE, "path")
      path.setAttribute("d", pathData)
      svg.appendChild(path)
    }
    icon.appendChild(svg)
    return icon
  }
}

const tokenMarks: Record<TokenKind, Decoration> = {
  skill: Decoration.mark({ class: "cm-composer-skill" }),
  command: Decoration.mark({ class: "cm-composer-command" }),
  mention: Decoration.mark({ class: "cm-composer-mention" }),
}
// Sits just before the skill mark, not inside it: colour its own span
const lightbulb = Decoration.widget({ widget: new LightbulbWidget(), side: 1 })

function buildTokens(state: EditorState): DecorationSet {
  const commandNames = state.facet(composerCommandNames)
  const code = codeRanges(state)
  const isInCode = (from: number, to: number) => code.some((range) => range.from < to && from < range.to)
  const decorations: Range<Decoration>[] = []
  const text = state.doc.toString()
  for (const match of text.matchAll(CANDIDATE)) {
    const token = tokenKind(match[0], text.slice(0, match.index).trim() === "", commandNames)
    if (!token) continue
    const from = match.index
    const to = from + token.length
    if (isInCode(from, to)) continue
    decorations.push(tokenMarks[token.kind].range(from, to))
    if (token.kind === "skill") decorations.push(lightbulb.range(from))
  }
  return Decoration.set(decorations, true)
}

const listLine = Decoration.line({ class: "cm-composer-list-line" })

/** A line decoration on every line inside a markdown list item. */
function buildListLines(state: EditorState): DecorationSet {
  const lineStarts = new Set<number>()
  syntaxTree(state).iterate({
    enter: (node) => {
      if (node.name !== "ListItem") return undefined
      const last = state.doc.lineAt(node.to).number
      for (let number = state.doc.lineAt(node.from).number; number <= last; number++) lineStarts.add(state.doc.line(number).from)
      return undefined
    },
  })
  return Decoration.set([...lineStarts].sort((a, b) => a - b).map((from) => listLine.range(from)))
}

const listPlugin = ViewPlugin.fromClass(
  class {
    decorations: DecorationSet
    constructor(view: EditorView) {
      this.decorations = buildListLines(view.state)
    }

    update(update: ViewUpdate) {
      if (update.docChanged || syntaxTree(update.startState) !== syntaxTree(update.state)) this.decorations = buildListLines(update.state)
    }
  },
  { decorations: (plugin) => plugin.decorations },
)

const tokenPlugin = ViewPlugin.fromClass(
  class {
    decorations: DecorationSet
    constructor(view: EditorView) {
      this.decorations = buildTokens(view.state)
    }

    update(update: ViewUpdate) {
      const isTreeChanged = syntaxTree(update.startState) !== syntaxTree(update.state)
      const isCommandNamesChanged = update.startState.facet(composerCommandNames) !== update.state.facet(composerCommandNames)
      if (update.docChanged || isTreeChanged || isCommandNamesChanged) this.decorations = buildTokens(update.state)
    }
  },
  { decorations: (plugin) => plugin.decorations },
)

/** Markdown syntax colours plus skill, command and mention tokens for the composer. */
export function composerHighlighting(): Extension {
  return [syntaxHighlighting(markdownStyle), tokenTheme, tokenPlugin, listPlugin]
}
