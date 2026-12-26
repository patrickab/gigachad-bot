// The markdown language of the draft fields: GFM with code fences in their own language and HTML tags in HTML's.
// - Stands in for `markdown()` of `@codemirror/lang-markdown`, whose import alone loads the HTML, CSS and JavaScript grammars;
//   here every grammar loads with the first fence or tag that needs it
// - Kept from there: comment keys, no indentation of the text itself, a link pasted over a selection makes it that link's text
// - Left out, as no draft field uses them: folding, tag completion and its list keys (markdownEditing.ts has the lists)
import { defineLanguageFacet, indentNodeProp, Language, languageDataProp, LanguageDescription, LanguageSupport, ParseContext, syntaxTree } from "@codemirror/language"
import { EditorView } from "@codemirror/view"
import { Parser, type SyntaxNodeRef } from "@lezer/common"
import { Emoji, GFM, parseCode, parser, Subscript, Superscript } from "@lezer/markdown"

const URL_PATTERN = /^(https?:\/\/|mailto:|xmpp:|www\.)/
/** Nodes a link cannot be put around. */
const NOT_LINKABLE = /link|processing|image|url/i

const DATA = defineLanguageFacet({ commentTokens: { block: { open: "<!--", close: "-->" } } })
/** HTML inside markdown, where an unclosed tag is no error. */
const HTML_IN_MARKDOWN = LanguageDescription.of({
  name: "HTML in markdown", load: () => import("@codemirror/lang-html").then((module) => module.html({ matchClosingTags: false })),
})

/** The parser of a language, one that skips the text until the language is loaded and the text is parsed again. */
const parserOf = (language: LanguageDescription) => language.support?.language.parser ?? ParseContext.getSkippingParser(language.load())

/** Asks for the HTML grammar only once a text holds a tag. */
class HtmlOnUse extends Parser {
  createParse(...request: Parameters<Parser["createParse"]>) {
    return parserOf(HTML_IN_MARKDOWN).createParse(...request)
  }
}

/** Whether `node` begins or ends inside `from`-`to` but not both, apart from marks at its edges (`**`). */
function crosses(node: SyntaxNodeRef, from: number, to: number): boolean {
  if (node.to <= from || node.from >= to || (node.from < from && node.to > to)) return false
  const { firstChild: first, lastChild: last } = node.node
  const isMarked = first && last && first.from === node.from && last.to === node.to && first.name.includes("Mark") && first.name === last.name
  const [start, end] = isMarked ? [first.to, last.from] : [node.from, node.to]
  return (from < start || to > end) && (start < from || end > to)
}

/** A link pasted over selected text makes the text a link. */
const pasteLinkOverSelection = (language: Language) => EditorView.domEventHandlers({
  paste: (event, view) => {
    const { from, to, empty } = view.state.selection.main
    const pasted = event.clipboardData?.getData("text/plain")
    if (empty || !pasted || !URL_PATTERN.test(pasted) || !language.isActiveAt(view.state, from, 1)) return false
    let isLinkable = true
    const check = (node: SyntaxNodeRef) => { if (NOT_LINKABLE.test(node.name) || crosses(node, from, to)) isLinkable = false }
    syntaxTree(view.state).iterate({ from, to, enter: check })
    if (!isLinkable) return false
    const url = pasted.startsWith("www.") ? `https://${pasted}` : pasted
    view.dispatch({ changes: [{ from, insert: "[" }, { from: to, insert: `](${url})` }], userEvent: "input.paste", scrollIntoView: true })
    return true
  },
})

/** Markdown whose code fences highlight `codeLanguages`. */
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
