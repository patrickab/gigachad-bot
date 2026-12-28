/**
 * Colours source code for display, finished code (`highlightCode`) and code still streaming in (`createIncrementalHighlighter`).
 * Fences inside a Markdown block are coloured only when their language was highlighted before.
 */
import type { GrammarState, HighlighterCore } from "shiki/core"
import { SCHEME_THEME } from "./schemeTheme.ts"
import type { GrammarSource } from "./shikiBundle.ts"

type Shiki = { highlighter: HighlighterCore; hastToHtml: typeof import("shiki/core").hastToHtml; grammarSources: GrammarSource[] }

const PLAIN_TEXT = "text"

let shikiPromise: Promise<Shiki> | null = null
const grammarRegistrations = new Map<string, Promise<void>>()

async function createShiki(): Promise<Shiki> {
  const { createHighlighterCore, createJavaScriptRegexEngine, hastToHtml, themes, grammarSources } = await import("./shikiBundle.ts")
  // The JS regex engine avoids shipping WASM
  const highlighter = await createHighlighterCore({ themes, langs: [], engine: createJavaScriptRegexEngine() })
  return { highlighter, hastToHtml, grammarSources }
}

/** A failed load is tried again at the next call. */
function getShiki(): Promise<Shiki> {
  shikiPromise ??= createShiki().catch((error: unknown) => {
    shikiPromise = null
    throw error
  })
  return shikiPromise
}

/** A failed load is tried again at the next call. */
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

/** Shiki with the grammar for `lang` registered. `language` is its Shiki name, plain text when unknown or not loadable. */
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
  // One theme for light and dark: its colours are CSS variables that follow the page
  themes: { dark: SCHEME_THEME },
  defaultColor: false,
} as const

/** Highlighted HTML. Unknown languages show as plain text, "" when highlighting fails. */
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

export interface HighlightedLines {
  preClass: string
  preStyle: Record<string, string>
  /** Markup of every line but the last, unchanged until the next line break. */
  settled: string
  /** Markup of the last line. */
  tail: string
}

export interface IncrementalHighlighter {
  /** Null when highlighting fails. Calls resolve in the order made. */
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
 * A highlighter for code that grows at its end, such as a streamed fence: a call costs only the lines that are new.
 * Any other code works too. The markup equals `highlightCode`'s, split at the last line.
 */
export function createIncrementalHighlighter(lang: string): IncrementalHighlighter {
  /** Null for plain text. */
  let settledGrammar: Grammar | null = null
  /** Null before the first line break. */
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
        // Registering a grammar replaces those that embed it (Markdown above all), and a state is valid only for its own grammar object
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
