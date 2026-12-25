// Pandoc-style dollar math for the markdown renderer: which `$` open math, `\( \)` delimiters, math inside raw HTML.
// - `escapeCurrencyDollars` escapes every non-math `$` before remark-math, which would otherwise pair any two dollars
// - The closing rule is stricter than pandoc: no letter, digit or `_` after it, so `"$HOME" "$PATH"` stays text
// - `singleDollarEnd` is that rule, also for the message box's live math (components/ui/composerEditor/liveMath.ts)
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

// `$$tex$$`, or `$tex$` without space inside its dollars and no word character after (so `$5 and $10` stays text).
const DOLLAR_MATH = /\$\$([\s\S]+?)\$\$|\$(?=\S)((?:\\\$|[^$])*?\S)\$(?![\p{L}\p{N}_])/gu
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
      return part.replace(DOLLAR_MATH, (_, display: string | undefined, inline: string | undefined) =>
        display !== undefined
          ? `<pre><code class="language-math">${display}</code></pre>`
          : `<code class="language-math">${inline}</code>`)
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
