/**
 * Colours source code for display with Shiki, finished code (`highlightCode`) and code still streaming in (`createIncrementalHighlighter`).
 *
 * - Shiki's core (`shikiBundle`) loads with the first code block, each grammar with the first block of its language
 * - Registering a grammar replaces the registered grammars that embed it, Markdown above all: a grammar state is valid only for the
 *   grammar object it came from
 * - Fences inside a Markdown block are coloured only when their language is already registered
 */
import type { GrammarState, HighlighterCore } from "shiki/core"
import { SCHEME_THEME } from "./schemeTheme.ts"
import type { GrammarSource } from "./shikiBundle.ts"

type Shiki = { highlighter: HighlighterCore; hastToHtml: typeof import("shiki/core").hastToHtml; grammarSources: GrammarSource[] }

const PLAIN_TEXT = "text"

let shikiPromise: Promise<Shiki> | null = null
/** Registrations by the grammar's Shiki name, under way or done. */
const grammarRegistrations = new Map<string, Promise<void>>()

async function createShiki(): Promise<Shiki> {
  const { createHighlighterCore, createJavaScriptRegexEngine, hastToHtml, themes, grammarSources } = await import("./shikiBundle.ts")
  // The JS regex engine avoids shipping WASM
  const highlighter = await createHighlighterCore({ themes, langs: [], engine: createJavaScriptRegexEngine() })
  return { highlighter, hastToHtml, grammarSources }
}

/** The shared highlighter, created on first use. A failed load is tried again at the next call. */
function getShiki(): Promise<Shiki> {
  shikiPromise ??= createShiki().catch((error: unknown) => {
    shikiPromise = null
    throw error
  })
  return shikiPromise
}

/** Registers a grammar once. A failed load is tried again at the next call. */
function registerGrammar(highlighter: HighlighterCore, { names: [name], load }: GrammarSource): Promise<void> {
  const known = grammarRegistrations.get(name)
  if (known) return known
  const registration = highlighter.loadLanguage(load).catch((error: unknown) => {
    grammarRegistrations.delete(name)
    throw error
  })
  grammarRegistrations.set(name, registration)
  return registration
}

/** The shared highlighter with the grammar for `lang` registered. `language` is its Shiki name, plain text when unknown or not loadable. */
async function getShikiFor(lang: string): Promise<Shiki & { language: string }> {
  const shiki = await getShiki()
  const source = shiki.grammarSources.find(({ names }) => names.includes(lang))
  if (!source) return { ...shiki, language: PLAIN_TEXT }
  try {
    await registerGrammar(shiki.highlighter, source)
    return { ...shiki, language: source.names[0] }
  } catch {
    return { ...shiki, language: PLAIN_TEXT }
  }
}

const SHIKI_OPTIONS = {
  // One theme for both app schemes, its colours are the scheme's variables. A second theme would repeat every token's colour
  themes: { dark: SCHEME_THEME },
  defaultColor: false,
} as const

/** HTML in the color scheme's syntax colors. Unknown languages fall back to plain text. Returns "" if highlighting fails. */
export async function highlightCode(code: string, lang: string): Promise<string> {
  const { highlighter: hl, language } = await getShikiFor(lang)
  try {
    return hl.codeToHtml(code, { lang: language, ...SHIKI_OPTIONS })
  } catch {
    try {
      return hl.codeToHtml(code, { lang: PLAIN_TEXT, ...SHIKI_OPTIONS })
    } catch {
      return ""
    }
  }
}

type Grammar = ReturnType<HighlighterCore["getLanguage"]>

/** Highlighted code as `CodeBlock` mounts it: Shiki's `<pre>` attributes, the markup of the settled lines and of the last line. */
export interface HighlightedLines {
  preClass: string
  preStyle: Record<string, string>
  /** `.line` spans of every line but the last, unchanged until the next line break. */
  settled: string
  /** The `.line` span of the last line. */
  tail: string
}

export interface IncrementalHighlighter {
  /** Highlight `code`. Null if highlighting fails. Calls resolve in the order made. */
  highlight(code: string): Promise<HighlightedLines | null>
}

const lineMarkup = (html: string) => html.slice(html.indexOf("<code>") + 6, html.lastIndexOf("</code>"))

function preAttributes(html: string): Pick<HighlightedLines, "preClass" | "preStyle"> {
  const [, preClass = "shiki", style = ""] = /^<pre class="([^"]*)" style="([^"]*)"/.exec(html) ?? []
  const preStyle: Record<string, string> = {}
  for (const declaration of style.split(";")) {
    const colon = declaration.indexOf(":")
    if (colon > 0) preStyle[declaration.slice(0, colon).trim()] = declaration.slice(colon + 1).trim()
  }
  return { preClass, preStyle }
}

/**
 * A highlighter for code that grows at its end, a streamed fence: each line is tokenized once, when the line after it starts,
 * and only the last line again per call. The markup equals `highlightCode`'s, split at the last line.
 *
 * - The grammar's state at the end of the settled lines is kept, the next lines continue from it (TextMate grammars work line by line)
 * - Code that is no continuation of the last call's starts over, and so does all code once its grammar was replaced
 * - Unknown languages fall back to plain text, as `highlightCode` does
 */
export function createIncrementalHighlighter(lang: string): IncrementalHighlighter {
  /** The grammar object `settled` and `state` come from, null for plain text. */
  let settledGrammar: Grammar | null = null
  /** The settled lines' text, null before the first line break. */
  let settledCode: string | null = null
  let settled = ""
  let state: GrammarState | undefined

  return {
    async highlight(code) {
      const shiki = await getShikiFor(lang)
      const { highlighter: hl, hastToHtml } = shiki
      let language = shiki.language
      const chunk = (text: string, grammarState: GrammarState | undefined) => {
        const hast = hl.codeToHast(text, { lang: language, ...SHIKI_OPTIONS, grammarState })
        return { html: hastToHtml(hast), state: hl.getLastGrammarState(hast) }
      }
      const startOver = (grammar: Grammar | null) => {
        settledGrammar = grammar
        settledCode = null
        settled = ""
        state = undefined
      }
      const run = (): HighlightedLines => {
        const lastBreak = code.lastIndexOf("\n")
        const complete = lastBreak < 0 ? null : code.slice(0, lastBreak)
        if (settledCode !== null && (complete === null || !(complete === settledCode || complete.startsWith(`${settledCode}\n`)))) startOver(settledGrammar)
        if (complete !== null && complete !== settledCode) {
          const added = chunk(settledCode === null ? complete : complete.slice(settledCode.length + 1), state)
          settled = settledCode === null ? lineMarkup(added.html) : `${settled}\n${lineMarkup(added.html)}`
          state = added.state
          settledCode = complete
        }
        const last = chunk(code.slice(lastBreak + 1), state).html
        return { ...preAttributes(last), settled, tail: lineMarkup(last) }
      }
      try {
        const grammar = language === PLAIN_TEXT ? null : hl.getLanguage(language)
        if (grammar !== settledGrammar) startOver(grammar)
        return run()
      } catch {
        startOver(null)
        language = PLAIN_TEXT
        try {
          return run()
        } catch {
          startOver(null)
          return null
        }
      }
    },
  }
}
