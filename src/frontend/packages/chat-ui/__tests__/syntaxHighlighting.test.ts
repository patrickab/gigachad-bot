/** Tests of the code highlighter: names it colours, failed loads, and streamed markup equal to the markup of a whole highlight. */
// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest"
import { createIncrementalHighlighter, highlightCode } from "../src/syntaxHighlighting"

/** The highlighter as a freshly loaded page has it, without any grammar registered. */
async function loadFreshHighlighting() {
  vi.resetModules()
  return import("../src/syntaxHighlighting")
}

describe("highlightCode", () => {
  // An unknown or unloadable grammar falls back to plain text without an error,
  // so a broken LikeC4 grammar would only show up as an uncoloured editor.
  it("tokenizes LikeC4 sources, also under the c4 fence alias", async () => {
    const source = "model {\n  shop = system 'Shop'\n}\n"
    const plain = await highlightCode(source, "text")
    for (const lang of ["likec4", "c4"]) {
      const html = await highlightCode(source, lang)
      expect(html).not.toBe(plain)
      expect(html).toMatch(/--shiki-dark:[^;"]+/)
    }
  })

  it("carries one colour per token and no light variant", async () => {
    const html = await highlightCode("const a = 'x' // note", "typescript")
    const tokenStyles = [...html.matchAll(/<span style="([^"]*)"/g)].map(([, style]) => style)
    expect(tokenStyles.length).toBeGreaterThan(1)
    for (const style of tokenStyles) expect(style).toMatch(/^--shiki-dark:[^;]+$/)
    expect(html).not.toContain("--shiki-light")
  })

  it("colours a language other grammars embed on its own", async () => {
    const fresh = await loadFreshHighlighting()
    const source = "local x = 'a'"
    expect(await fresh.highlightCode(source, "lua")).not.toBe(await fresh.highlightCode(source, "text"))
  })

  describe("after a failed load", () => {
    const source = "local x = 'a'"
    afterEach(() => {
      vi.doUnmock("../src/shikiBundle.ts")
    })

    it("loads the highlighter again at the next call", async () => {
      vi.doMock("../src/shikiBundle.ts", () => {
        throw new Error("chunk failed")
      })
      const fresh = await loadFreshHighlighting()
      await expect(fresh.highlightCode(source, "lua")).rejects.toThrow()

      vi.doUnmock("../src/shikiBundle.ts")
      expect(await fresh.highlightCode(source, "lua")).toBe(await highlightCode(source, "lua"))
    })

    it("shows plain text without the grammar and loads it again at the next call", async () => {
      let isOffline = true
      vi.doMock("../src/shikiBundle.ts", async (importOriginal) => {
        const bundle = await importOriginal<typeof import("../src/shikiBundle")>()
        const grammarSources = bundle.grammarSources.map((source) => ({
          ...source,
          load: () => (isOffline ? Promise.reject(new Error("chunk failed")) : source.load()),
        }))
        return { ...bundle, grammarSources }
      })
      const fresh = await loadFreshHighlighting()
      const highlighter = fresh.createIncrementalHighlighter("lua")
      const code = `${source}\n${source}`
      const plain = await highlighter.highlight(code)
      expect(plain?.tail).toBe('<span class="line"><span>local x = \'a\'</span></span>')

      isOffline = false
      const coloured = await highlighter.highlight(code)
      expect(coloured).toEqual(await createIncrementalHighlighter("lua").highlight(code))
      expect(coloured?.settled).not.toBe(plain?.settled)
    })
  })
})

describe("createIncrementalHighlighter", () => {
  const whole = (lines: { settled: string; tail: string } | null) => (lines ? (lines.settled ? `${lines.settled}\n${lines.tail}` : lines.tail) : null)
  const markup = (html: string) => html.slice(html.indexOf("<code>") + 6, html.lastIndexOf("</code>"))

  it("gives a streamed fence the markup of a whole highlight at every length, across multi-line strings", async () => {
    const samples: [string, string][] = [
      ["python", 'def f(x):\n    """doc\n    string"""\n    return f"{x} and \'q\'"\n\nclass A:\n    pass'],
      ["ts", "const a = `line ${1 +\n  2} more\n`\n/* open\n comment */ let b: number = 1"],
      ["nosuchlang", "plain\ntext"],
    ]
    for (const [lang, source] of samples) {
      const highlighter = createIncrementalHighlighter(lang)
      for (let length = 1; length <= source.length; length++) {
        const code = source.slice(0, length)
        expect(whole(await highlighter.highlight(code)), `${lang} at ${length}`).toBe(markup(await highlightCode(code, lang)))
      }
    }
  }, 30_000)

  it("keeps the markup of a whole highlight when a grammar is registered in the middle of a Markdown fence", async () => {
    const fresh = await loadFreshHighlighting()
    const source = "# Title\n\n```ts\nconst a = `open\nstill` + 1\n```\n\n**bold**"
    const registeredAt = source.indexOf("still")
    const highlighter = fresh.createIncrementalHighlighter("markdown")
    for (let length = 1; length <= source.length; length++) {
      if (length === registeredAt) await fresh.highlightCode("let b = 1", "typescript")
      const code = source.slice(0, length)
      expect(whole(await highlighter.highlight(code)), `at ${length}`).toBe(markup(await fresh.highlightCode(code, "markdown")))
    }
    // The registration reached the fence, so the held state did become stale
    expect(whole(await highlighter.highlight(source))).toContain(markup(await fresh.highlightCode("const a = `open", "ts")))
  })

  it("starts over when the code is no continuation, and carries Shiki's pre attributes", async () => {
    const highlighter = createIncrementalHighlighter("python")
    await highlighter.highlight('x = """open\nstill')
    const lines = await highlighter.highlight("y = 1\nz = 2")
    expect(whole(lines)).toBe(markup(await highlightCode("y = 1\nz = 2", "python")))
    expect(lines?.preClass).toContain("shiki")
    expect(lines?.preStyle["--shiki-dark"]).toBe("var(--ink)")
  })
})
