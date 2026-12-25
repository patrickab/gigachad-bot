// Pandoc-style dollar math for the markdown renderer: which `$` open math, `\( \)` delimiters, math inside raw HTML.
// - `escapeCurrencyDollars` escapes every non-math `$` before remark-math, which would otherwise pair any two dollars
// - The closing rule is stricter than pandoc: no letter, digit or `_` after it, so `"$HOME" "$PATH"` stays text
// - `singleDollarEnd` is that rule, also for the message box's live math (components/ui/composerEditor/liveMath.ts)
// - `mapAroundMath` splits raw HTML and table cells (markdownTables.ts) into text and formulas by that rule
// - `CODE` is the one pattern of what counts as code; both text steps leave it alone

const VERBATIM_TAGS = ["code", "pre", "kbd", "samp", "script", "style"]
const VERBATIM_ELEMENT = VERBATIM_TAGS.map((tag) => `<${tag}\\b[\\s\\S]*?</${tag}>`).join("|")
/** Fences (an open one reaches to the end) and inline code, which may break a line but not span paragraphs. */
const MARKDOWN_CODE = /```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`(?:[^`\n]|\n(?![ \t]*\n))*`/
const CODE = `${VERBATIM_ELEMENT}|${MARKDOWN_CODE.source}`
const CODE_SEGMENT = new RegExp(`(${CODE}|<[a-zA-Z/][^>\\n]*>)`, "g")
// Without the lone tags of `CODE_SEGMENT`: in `\(x<y\) and \(z>0\)` they would match `<y\) and \(z>`
const CODE_OR_DELIMITER = new RegExp(`${CODE}|\\\\[[\\]()]`, "g")
const DOLLARS_OF_DELIMITER: Record<string, string> = { "\\[": "$$", "\\]": "$$", "\\(": "$", "\\)": "$" }
const isWordChar = (c: string | undefined) => c !== undefined && /[\p{L}\p{N}_]/u.test(c)
const isSpace = (c: string | undefined) => c === undefined || /\s/.test(c)

/** Escape the `$` of `text` that are not Pandoc single-dollar math (see `escapeCurrencyDollars`). */
function escapeTextDollars(text: string): string {
  let out = ""
  let i = 0
  while (i < text.length) {
    const c = text[i]
    if (c === "\\") {
      out += text.slice(i, i + 2)
      i += 2
    } else if (c !== "$") {
      out += c
      i++
    } else if (text[i + 1] === "$") {
      // `$$…$$` display math is left to remark-math.
      out += "$$"
      i += 2
    } else {
      const end = singleDollarEnd(text, i)
      if (end === -1) {
        out += "\\$"
        i++
      } else {
        out += text.slice(i, end + 1)
        i = end + 1
      }
    }
  }
  return out
}

/** Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. */
export function singleDollarEnd(text: string, open: number): number {
  if (isSpace(text[open + 1])) return -1
  for (let j = open + 1; j < text.length; j++) {
    const c = text[j]
    if (c === "\\") j++
    else if (c === "\n" && text[j + 1] === "\n") return -1
    else if (c === "$" && !isSpace(text[j - 1]) && !isWordChar(text[j + 1])) return j
  }
  return -1
}

const BARE_DOLLAR = /(?<!\\)\$/

/**
 * Apply `text` to the parts of `value` outside math and `math` to the formulas, dollars included.
 *
 * - A formula is a match of `displayMath`, or `$…$` closed by `singleDollarEnd`
 * - `$…$` holds no unescaped `$` here, so a price never takes in the formula after it
 */
export function mapAroundMath(
  value: string,
  displayMath: RegExp,
  text: (part: string) => string,
  math: (formula: string, isDisplay: boolean) => string,
): string {
  const displayOrDollar = new RegExp(`${displayMath.source}|\\$`, "g")
  let result = ""
  let textStart = 0
  let match: RegExpExecArray | null
  while ((match = displayOrDollar.exec(value))) {
    const start = match.index
    const isDisplay = match[0] !== "$"
    let end = start + match[0].length
    if (!isDisplay) {
      const close = singleDollarEnd(value, start)
      const tex = value.slice(start + 1, close)
      if (close === -1 || tex === "" || BARE_DOLLAR.test(tex)) continue
      end = close + 1
      displayOrDollar.lastIndex = end
    }
    result += text(value.slice(textStart, start)) + math(value.slice(start, end), isDisplay)
    textStart = end
  }
  return result + text(value.slice(textStart))
}

/**
 * Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is
 * preceded by a non-space and, stricter than pandoc, not followed by a letter, digit or `_`.
 * Every other `$` becomes `\$`, so "costs $5 and $10" stays text.
 * Code spans, fences and already escaped `\$` are untouched. Run before `normalizeMathDelimiters`.
 */
export function escapeCurrencyDollars(input: string): string {
  if (input.indexOf("$") === -1) return input
  return input
    .split(CODE_SEGMENT)
    .map((seg, i, all) => {
      if (i % 2 === 1) return seg
      // Text between two HTML tags is raw HTML, which remark does not read as markdown: `htmlMathToCode` owns it.
      const inHtml = i > 0 && i < all.length - 1 && all[i - 1].startsWith("<") && all[i + 1].startsWith("<")
      return inHtml ? seg : escapeTextDollars(seg)
    })
    .join("")
}

/** Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code. */
export function normalizeMathDelimiters(input: string): string {
  if (input.indexOf("\\(") === -1 && input.indexOf("\\[") === -1) return input
  return input.replace(CODE_OR_DELIMITER, (match) => DOLLARS_OF_DELIMITER[match] ?? match)
}

const HTML_DISPLAY_MATH = /\$\$[\s\S]+?\$\$/
const HTML_TAG = /(<[^>]*>)/
const VERBATIM_TAG = new RegExp(`^<(/?)(?:${VERBATIM_TAGS.join("|")})\\b`, "i")

/** `html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags. */
export function htmlMathToCode(html: string): string {
  if (!html.includes("$")) return html
  let verbatimDepth = 0
  return html
    .split(HTML_TAG)
    .map((part, i) => {
      if (i % 2 === 1) {
        const verbatim = VERBATIM_TAG.exec(part)
        if (verbatim && !part.endsWith("/>")) verbatimDepth = Math.max(0, verbatimDepth + (verbatim[1] ? -1 : 1))
        return part
      }
      if (verbatimDepth > 0) return part
      return mapAroundMath(part, HTML_DISPLAY_MATH, (text) => text, (formula, isDisplay) =>
        isDisplay
          ? `<pre><code class="language-math">${formula.slice(2, -2)}</code></pre>`
          : `<code class="language-math">${formula.slice(1, -1)}</code>`)
    })
    .join("")
}

interface MarkdownNode {
  type: string
  value?: string
  children?: MarkdownNode[]
}

function rewriteHtmlMath(node: MarkdownNode): void {
  if (node.type === "html" && node.value) node.value = htmlMathToCode(node.value)
  node.children?.forEach(rewriteHtmlMath)
}

/**
 * Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `<table>` cells).
 *
 * - KaTeX picks the `language-math` code up after the sanitizer, which keeps `language-*` classes
 */
export function remarkHtmlMath() {
  return rewriteHtmlMath
}
