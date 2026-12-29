// The markdown language of the draft fields: GFM with code fences and HTML tags highlighted in their own language, each
// grammar loaded on first use. A link pasted over a selection makes the selection its text. Also tells where a draft holds code.
// Not `markdown()` of `@codemirror/lang-markdown`: its import alone loads the HTML, CSS and JavaScript grammars.
import { defineLanguageFacet, indentNodeProp, Language, languageDataProp, LanguageDescription, LanguageSupport, ParseContext, syntaxTree } from "@codemirror/language"
import type { EditorState } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import { Parser, type SyntaxNodeRef } from "@lezer/common"
import { Emoji, GFM, parseCode, parser, Subscript, Superscript } from "@lezer/markdown"

const URL_PATTERN = /^(https?:\/\/|mailto:|xmpp:|www\.)/
const NOT_LINKABLE_NODE = /link|processing|image|url/i
const CODE_NODE_NAMES = new Set(["InlineCode", "FencedCode", "CodeBlock"])

const DATA = defineLanguageFacet({ commentTokens: { block: { open: "<!--", close: "-->" } } })
const HTML_IN_MARKDOWN = LanguageDescription.of({
  name: "HTML in markdown", load: () => import("@codemirror/lang-html").then((module) => module.html({ matchClosingTags: false })),
})

/** Starts loading the language when needed and skips its text until then. */
const parserOf = (language: LanguageDescription) => language.support?.language.parser ?? ParseContext.getSkippingParser(language.load())

class HtmlOnUse extends Parser {
  createParse(...request: Parameters<Parser["createParse"]>) {
    return parserOf(HTML_IN_MARKDOWN).createParse(...request)
  }
}

/** Whether `node` begins or ends inside `from`-`to` but not both, marks at its edges (`**`) aside. */
function crosses(node: SyntaxNodeRef, from: number, to: number): boolean {
  if (node.to <= from || node.from >= to || (node.from < from && node.to > to)) return false
  const { firstChild: first, lastChild: last } = node.node
  const isMarked = first && last && first.from === node.from && last.to === node.to && first.name.includes("Mark") && first.name === last.name
  const [start, end] = isMarked ? [first.to, last.from] : [node.from, node.to]
  return (from < start || to > end) && (start < from || end > to)
}

const pasteLinkOverSelection = (language: Language) => EditorView.domEventHandlers({
  paste: (event, view) => {
    const { from, to, empty } = view.state.selection.main
    const pasted = event.clipboardData?.getData("text/plain")
    if (empty || !pasted || !URL_PATTERN.test(pasted) || !language.isActiveAt(view.state, from, 1)) return false
    let isLinkable = true
    const check = (node: SyntaxNodeRef) => { if (NOT_LINKABLE_NODE.test(node.name) || crosses(node, from, to)) isLinkable = false }
    syntaxTree(view.state).iterate({ from, to, enter: check })
    if (!isLinkable) return false
    const url = pasted.startsWith("www.") ? `https://${pasted}` : pasted
    view.dispatch({ changes: [{ from, insert: "[" }, { from: to, insert: `](${url})` }], userEvent: "input.paste", scrollIntoView: true })
    return true
  },
})

/** Inline code and code blocks, in document order. */
export function codeRanges(state: EditorState): { from: number; to: number }[] {
  const ranges: { from: number; to: number }[] = []
  syntaxTree(state).iterate({
    enter: (node) => {
      if (!CODE_NODE_NAMES.has(node.name)) return undefined
      ranges.push({ from: node.from, to: node.to })
      return false
    },
  })
  return ranges
}

export function draftMarkdown(codeLanguages: readonly LanguageDescription[]): LanguageSupport {
  const language = new Language(DATA, parser.configure([
    GFM, Subscript, Superscript, Emoji,
    { props: [indentNodeProp.add({ Document: () => null }), languageDataProp.add({ Document: DATA })] },
    parseCode({
      codeParser: (info) => {
        const found = LanguageDescription.matchLanguageName(codeLanguages, /\S*/.exec(info)![0], true)
        return found && parserOf(found)
      },
      htmlParser: new HtmlOnUse(),
    }),
  ]), [], "markdown")
  return new LanguageSupport(language, pasteLinkOverSelection(language))
}
