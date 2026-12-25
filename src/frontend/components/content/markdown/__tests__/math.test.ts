// Which dollars in a text are formulas and which are prices or code.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { markdown } from "@codemirror/lang-markdown"
import { EditorState } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import remarkMath from "remark-math"
import remarkParse from "remark-parse"
import { unified } from "unified"
import { escapeCurrencyDollars as esc, htmlMathToCode, normalizeMathDelimiters } from "@/components/content/markdown/math"
import { liveMath } from "@/components/ui/composerEditor/liveMath"

describe("escapeCurrencyDollars", () => {
  it("escapes currency", () => {
    expect(esc("costs $5 and $10")).toBe("costs \\$5 and \\$10")
    expect(esc("$5")).toBe("\\$5")
    expect(esc("pay $ 5 now")).toBe("pay \\$ 5 now")
  })
  it("keeps math", () => {
    expect(esc("$x^2$")).toBe("$x^2$")
    expect(esc("a $a+b$ b, $$\\int x$$")).toBe("a $a+b$ b, $$\\int x$$")
    expect(esc("\\(x\\) and $y$")).toBe("\\(x\\) and $y$")
    expect(esc("$\\int f$")).toBe("$\\int f$")
    expect(esc("$x^2$, done")).toBe("$x^2$, done")
  })
  it("rejects a closing dollar before a digit or after a space", () => {
    expect(esc("$x$5")).toBe("\\$x\\$5")
    expect(esc("$x $")).toBe("\\$x \\$")
  })
  it("handles mixed lines", () => {
    expect(esc("$x$ costs $5")).toBe("$x$ costs \\$5")
    expect(esc("$x^2$ is not $5 or $10")).toBe("$x^2$ is not \\$5 or \\$10")
  })
  it("leaves escaped dollars", () => {
    expect(esc("\\$5 and \\$10")).toBe("\\$5 and \\$10")
  })
  it("does not pair across paragraphs", () => {
    expect(esc("$5\n\nand $x$")).toBe("\\$5\n\nand $x$")
  })
  it("leaves code unchanged", () => {
    expect(esc("`$5 and $10` $5")).toBe("`$5 and $10` \\$5")
    expect(esc("```\n$5 and $10\n```\n$3")).toBe("```\n$5 and $10\n```\n\\$3")
    expect(esc("~~~\n$5\n~~~")).toBe("~~~\n$5\n~~~")
  })
})

it("leaves text between HTML tags", () => {
  expect(esc("<td>$5 and $10</td> $5")).toBe("<td>$5 and $10</td> \\$5")
})

describe("htmlMathToCode", () => {
  const inline = (tex: string) => `<code class="language-math">${tex}</code>`
  const display = (tex: string) => `<pre><code class="language-math">${tex}</code></pre>`

  it.each([
    ['"$HOME" "$PATH"'],
    ["costs $5 and $10"],
    ["the $n$th"],
    ["$a$_b"],
    ["$x$5"],
    ["$a\n\nb$"],
    ["$a\\$ b"],
    ["a $$ b"],
  ])("keeps %j as text", (text) => {
    expect(htmlMathToCode(`<td>${text}</td>`)).toBe(`<td>${text}</td>`)
  })
  it.each([
    ["$x^2$, done", `${inline("x^2")}, done`],
    ["$x$ costs $5", `${inline("x")} costs $5`],
    ["$5 and $x$", `$5 and ${inline("x")}`],
    ["$a\nb$", inline("a\nb")],
    ["$a\\$b$", inline("a\\$b")],
    ["$5 and $$y$$", `$5 and ${display("y")}`],
  ])("renders the math of %j", (text, html) => {
    expect(htmlMathToCode(`<td>${text}</td>`)).toBe(`<td>${html}</td>`)
  })
})

describe("normalizeMathDelimiters", () => {
  it.each([
    ["an open fence", "```latex\n\\[ x \\]"],
    ["a closed fence", "```latex\n\\[ x \\]\n```"],
    ["a ~~~ fence", "~~~latex\n\\[ x \\]\n~~~"],
    ["a pre element", "<pre>\\(a\\)\n\\[ x \\]</pre>"],
    ["inline code", "`\\(a\\)`"],
    ["inline code over a line break", "`\\(a\n\\)`"],
  ])("keeps delimiters in %s", (_case, code) => {
    expect(normalizeMathDelimiters(`\\(y\\) ${code}`)).toBe(`$y$ ${code}`)
  })
  it("converts delimiters in text, also around comparison signs", () => {
    expect(normalizeMathDelimiters("\\(x<y\\) and \\(z>0\\)")).toBe("$x<y$ and $z>0$")
    expect(normalizeMathDelimiters("<td>\\(x\\)</td> \\[ y \\]")).toBe("<td>$x$</td> $$ y $$")
    expect(normalizeMathDelimiters("a stray ` tick\n\n\\(x\\) `")).toBe("a stray ` tick\n\n$x$ `")
  })
})

/** Formulas the message box renders while `text` is drafted, the cursor at its end. */
function draftFormulas(text: string): string[] {
  const state = EditorState.create({ doc: text, selection: { anchor: text.length }, extensions: [markdown(), liveMath()] })
  const formulas: string[] = []
  for (const decorations of state.facet(EditorView.decorations)) {
    if (typeof decorations === "function") continue
    decorations.between(0, text.length, (_from, _to, decoration) => { formulas.push(decoration.spec.widget.tex.trim()) })
  }
  return formulas
}

interface MarkdownNode { type: string; value?: string; children?: MarkdownNode[] }

function formulasIn(node: MarkdownNode): string[] {
  const isFormula = node.type === "math" || node.type === "inlineMath"
  return isFormula ? [(node.value ?? "").trim()] : (node.children ?? []).flatMap(formulasIn)
}

/** Formulas of `text` as a sent message, read the way `LaTeXMarkdown` does. */
function sentFormulas(text: string): string[] {
  return formulasIn(unified().use(remarkParse).use(remarkMath).parse(normalizeMathDelimiters(esc(text))))
}

describe("the draft and the sent message", () => {
  it.each([
    ["a formula", "see $x^2$ here", ["x^2"]],
    ["a formula before punctuation", "$x$-axis, $y$.", ["x", "y"]],
    ["shell variables", '"$HOME" "$PATH"', []],
    ["a letter after the closing dollar", "the $n$th", []],
    ["a non-ASCII letter after the closing dollar", "$x$ü", []],
    ["an underscore after the closing dollar", "$a$_b", []],
    ["a digit after the closing dollar", "$x$5", []],
    ["prices", "costs $5 and $10", []],
    ["a price beside a formula", "$x$ costs $5", ["x"]],
    ["spaces inside the dollars", "$ 5 and $x$", ["x"]],
    ["an escaped dollar", "a \\$x$ b", []],
    ["a line break", "$a\nb$", ["a\nb"]],
    ["a blank line", "$a\n\nb$", []],
    ["display math in a line", "a $x$ and $$y$$ b", ["x", "y"]],
    ["display math on its own lines", "$$\na+b\n$$\n", ["a+b"]],
    ["inline code", "`$x$` and $y$", ["y"]],
    ["a code fence", "```\n$x$\n```\n$y$", ["y"]],
  ])("find the same formulas in %s", (_case, text, formulas) => {
    // The trailing text keeps the cursor off every formula
    const message = `${text} .`
    expect({ draft: draftFormulas(message), sent: sentFormulas(message) }).toEqual({ draft: formulas, sent: formulas })
  })
})

describe("escapeCurrencyDollars closing rule", () => {
  it("keeps shell variables as text", () => {
    const notice = '$ bash -c exec "$HOME/git/gigachad-bot/redeploy.sh" landed gigachad "$FACTORY_REPO" "$FACTORY_BRANCH" "$FACTORY_COMMIT"'
    expect(esc(notice)).toBe(notice.replaceAll("$", "\\$"))
  })
  it("rejects a closing dollar before a letter or underscore", () => {
    expect(esc("$n$th")).toBe("\\$n\\$th")
    expect(esc("$a$_b")).toBe("\\$a\\$_b")
  })
})
