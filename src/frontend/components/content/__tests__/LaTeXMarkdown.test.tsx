// Everything the shared markdown display does with a text: HTML, formulas, streams, tables, checkboxes, block editing, links and images.
import katex from "katex"
import { useState } from "react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { composerEditor, draftCaret, draftText, pressKey, typeInto } from "@/components/ui/__tests__/composerDriver"
import { apiRoot, fileViewerRawUrl } from "@/lib/client"
import { loadKatex } from "@/components/content/markdown/katex"

// Drawn at once in these tests: KaTeX and the block editor otherwise load on use
beforeAll(async () => { await Promise.all([loadKatex(), import("@/components/content/markdown/BlockLayer")]) })

async function renderMarkdown(content: string): Promise<HTMLElement> {
  const { container } = render(<LaTeXMarkdown content={content} />)
  await waitFor(() => expect(container.querySelector("[data-markdown-root] > *")).not.toBeNull())
  return container
}

describe("LaTeXMarkdown angle brackets", () => {
  it.each([
    ["a <b> c", "a <b> c"],
    ["use <skill> and <num> here", "use <skill> and <num> here"],
    ["x <...> y", "x <...> y"],
    ["<i> alone", "<i> alone"],
  ])("shows %s literally", async (content, text) => {
    const container = await renderMarkdown(content)
    expect(container.textContent).toBe(text)
    expect(container.querySelector("b, i")).toBeNull()
  })
  it("keeps a closed allowed tag as HTML", async () => {
    const container = await renderMarkdown("<b>bold</b> text")
    expect(container.querySelector("b")?.textContent).toBe("bold")
  })
})

describe("LaTeXMarkdown dollars", () => {
  it.each([
    '$ bash -c exec "$HOME/git/gigachad-bot/redeploy.sh" landed gigachad "$FACTORY_REPO" "$FACTORY_BRANCH" "$FACTORY_COMMIT"',
    "$24 and $30",
    "run `$HOME/x` now",
  ])("keeps %s as text", async (content) => {
    const container = await renderMarkdown(content)
    expect(container.querySelector(".katex")).toBeNull()
    expect(container.textContent).toBe(content.replaceAll("`", ""))
  })
  it.each(["$x^2$", "$\\int f$", "$$\\int f$$"])("renders %s as math", async (content) => {
    const container = await renderMarkdown(content)
    await waitFor(() => expect(container.querySelector(".katex")).not.toBeNull())
  })
})

describe("LaTeXMarkdown formulas", () => {
  it.each([
    ["an unknown command in the formula", "\\nope x"],
    ["TeX that cannot be parsed", "\\frac{1"],
  ])("shows %s", async (_, tex) => {
    const container = await renderMarkdown(`before $${tex}$ after`)
    expect(container.querySelector(".katex, .katex-error")?.textContent).toContain(tex)
    expect(container.textContent).toMatch(/^before .* after$/)
  })
  it("creates none from raw HTML", async () => {
    const container = await renderMarkdown('<gc-formula>x^2</gc-formula> <span class="katex">y</span>')
    expect(container.querySelector(".katex")).toBeNull()
    expect(container.textContent).toContain("<gc-formula>x^2</gc-formula>")
  })
  it("renders math inside raw HTML tables, leaving prices and verbatim tags as text", () => {
    const html = String.raw`<table><tr><td> $\chi _ { \mathrm { P Q M } } ^ { 2 } \downarrow$ </td><td>$5 and $10</td><td><code>$a$</code></td></tr></table>`
    const { container } = render(<LaTeXMarkdown content={html} />)
    const cells = container.querySelectorAll("td")

    expect(cells[0].querySelector(".katex annotation")?.textContent).toBe(String.raw`\chi _ { \mathrm { P Q M } } ^ { 2 } \downarrow`)
    expect(cells[1].textContent).toBe("$5 and $10")
    expect(cells[2].querySelector(".katex")).toBeNull()
    expect(cells[2].textContent).toBe("$a$")
  })
  it("sorts a table column of formulas by the TeX", async () => {
    render(<LaTeXMarkdown content={"| f |\n|---|\n| $x_{10}$ |\n| $x_{9}$ |\n| $x_{11}$ |"} />)
    await screen.findByRole("table")
    fireEvent.click(screen.getByRole("button", { name: /^f/ }))
    const shown = screen.getAllByRole("cell").map((cell) => cell.querySelector("annotation")?.textContent)
    expect(shown).toEqual(["x_{9}", "x_{10}", "x_{11}"])
  })
})

describe("LaTeXMarkdown drawing of formulas", () => {
  const MORE_FORMULAS_THAN_CACHED = 501
  afterEach(() => { vi.restoreAllMocks() })

  it("draws a formula once for all texts", async () => {
    const draw = vi.spyOn(katex, "renderToString")
    await renderMarkdown("one $c_{shared}$")
    const container = await renderMarkdown("another $c_{shared}$")
    expect(container.querySelector(".katex")).not.toBeNull()
    expect(draw).toHaveBeenCalledTimes(1)
  })

  it("draws none again while its text grows, however many there are", async () => {
    const draw = vi.spyOn(katex, "renderToString").mockReturnValue('<span class="katex"></span>')
    const content = Array.from({ length: MORE_FORMULAS_THAN_CACHED }, (_, index) => `$g_{${index}}$`).join(" ")
    const { container, rerender } = render(<LaTeXMarkdown content={content} streaming />)
    await waitFor(() => expect(container.querySelectorAll(".katex")).toHaveLength(MORE_FORMULAS_THAN_CACHED))
    rerender(<LaTeXMarkdown content={`${content} grown`} streaming />)
    await waitFor(() => expect(container.textContent).toContain("grown"))
    expect(draw).toHaveBeenCalledTimes(MORE_FORMULAS_THAN_CACHED)
  })
})

describe("LaTeXMarkdown end of a stream", () => {
  const STREAMED_CHARS = 5
  /** The HTML without what nobody sees: space between blocks, and the empty attribute a removed style leaves. */
  const shownHtml = (root: HTMLElement) => root.innerHTML.replaceAll(">\n<", "><").replaceAll(' style=""', "")

  it.each([
    ["a code fence left open", "Run\n\n```python\nx = 1\n\n# costs $5\ny = 2", "pre, code"],
    ["a list that continues after a blank line", "- one\n- two\n\n- three\n  - nested\n\n  more of three", "li li"],
    ["a table", "Values\n\n| a | b |\n|---|---|\n| 1 | $x$ |\n| 2 | **y** |\n\nAfter", "td .katex"],
    ["a formula over several lines", "So\n\n$$\n\\begin{aligned}\na &= b \\\\\n\n&= c\n\\end{aligned}\n$$\n\nAnd\n\n\\[\nd\n\\]\n\ntoo", ".katex-display"],
    ["a link defined further down", "See [the docs][docs].\n\n- an item\n\n[docs]: https://example.com/docs\n\nEnd", "a[href='https://example.com/docs']"],
    ["a price beside a formula", "It costs $5 and $10, while $x^2$ grows.\n\nThen \\(y\\) for $3.", ".katex"],
  ])("shows %s like a text drawn at once", async (_, content, drawn) => {
    const fresh = await renderMarkdown(content)
    const { container, rerender } = render(<LaTeXMarkdown content="" streaming />)
    for (let end = STREAMED_CHARS; end < content.length; end += STREAMED_CHARS) {
      rerender(<LaTeXMarkdown content={content.slice(0, end)} streaming />)
    }
    rerender(<LaTeXMarkdown content={content} streaming />)
    rerender(<LaTeXMarkdown content={content} />)

    expect(fresh.querySelector(drawn)).not.toBeNull()
    expect(shownHtml(container)).toBe(shownHtml(fresh))
  })
  it("keeps the mounted nodes and renders unbalanced markdown like a text that never streamed", async () => {
    const content = "# Title\n\n- one\n- $x$ and **two"
    const fresh = await renderMarkdown(content)
    const { container, rerender } = render(<LaTeXMarkdown content={content} streaming />)
    await waitFor(() => expect(container.querySelector("li")).not.toBeNull())
    const [heading, item] = [container.querySelector("h1"), container.querySelector("li")]
    expect(item?.closest("ul")?.querySelector("strong")?.textContent).toBe("two")

    rerender(<LaTeXMarkdown content={content} />)
    expect(container.contains(heading)).toBe(true)
    expect(container.contains(item)).toBe(true)
    expect(shownHtml(container)).toBe(shownHtml(fresh))
  })
  it("keeps the mounted code block, also where the table becomes editable then", async () => {
    const content = "```python\nx = 1\n```\n\n| a |\n|---|\n| 1 |"
    const onContentChange = () => {}
    const { container, rerender } = render(<LaTeXMarkdown content={content} onContentChange={onContentChange} streaming />)
    const block = await waitFor(() => container.querySelector("[data-markdown-root] > div > :first-child > *")!)
    expect(block.textContent).toContain("x = 1")

    rerender(<LaTeXMarkdown content={content} onContentChange={onContentChange} />)
    expect(container.querySelector("[data-table-add]")).not.toBeNull()
    expect(container.contains(block)).toBe(true)
  })
})

describe("LaTeXMarkdown tables", () => {
  const TABLE = "| a | b |\n|---|---|\n| 1 | **2** |"
  let source = TABLE
  function Editable({ initial }: { initial: string }) {
    const [content, setContent] = useState(initial)
    return <LaTeXMarkdown content={content} onContentChange={(next) => { source = next; setContent(next) }} />
  }
  const field = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Table cell" })

  it("is read-only without onContentChange", async () => {
    const container = await renderMarkdown(TABLE)
    fireEvent.click(await screen.findByText("1"))
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(container.querySelector("button, [tabindex]")).toBeNull()
  })
  it("edits a cell's source, moves on with Tab and cancels with Escape", async () => {
    source = TABLE
    render(<Editable initial={TABLE} />)
    fireEvent.click(await screen.findByText("1"))
    fireEvent.change(field(), { target: { value: "one" } })
    fireEvent.keyDown(field(), { key: "Tab" })
    expect(source).toBe("| a | b |\n|---|---|\n| one | **2** |")
    expect(field().value).toBe("**2**")
    fireEvent.change(field(), { target: { value: "gone" } })
    fireEvent.keyDown(field(), { key: "Escape" })
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(source).toContain("**2**")
  })
  it("never writes over another row when the text changes under an open cell", async () => {
    const rows = "| h | n |\n|---|---|\n| a | 1 |\n| b | 2 |"
    const changed = rows.replace("| a |", "| new | 2 |\n| a |")
    const writes: string[] = []
    const markdown = (content: string) => <LaTeXMarkdown content={content} onContentChange={(next) => writes.push(next)} />
    const { rerender } = render(markdown(rows))
    fireEvent.click(await screen.findByText("2"))
    rerender(markdown(changed))
    fireEvent.change(field(), { target: { value: "typed" } })
    fireEvent.blur(field())
    fireEvent.keyDown(field(), { key: "Tab" })
    expect(field().value).toBe("typed")
    fireEvent.change(field(), { target: { value: "2" } })
    fireEvent.blur(field())
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(writes).toEqual([])
  })
  it("adds a row", async () => {
    render(<Editable initial={TABLE} />)
    fireEvent.click(await screen.findByRole("button", { name: "Add row" }))
    expect(source).toBe(`${TABLE}\n|  |  |`)
  })
})

describe("LaTeXMarkdown toggles", () => {
  it.each(["<details>\n<summary>More</summary>\n\n**inside**\n\n</details>", "<details>\n<summary>More</summary>\n\n**inside**"])("renders markdown inside %j", async (content) => {
    const container = await renderMarkdown(content)
    expect(container.querySelector("details > summary")?.textContent).toBe("More")
    expect(container.querySelector("details strong")?.textContent).toBe("inside")
    expect(container.textContent).not.toContain("<")
  })
})

describe("LaTeXMarkdown blocks and outline", () => {
  const source = "# One\n\n- a\n- b\n\n## Two\n\n## Three\n"

  it("edits the clicked block as markdown, Enter opens the next item, Escape discards", async () => {
    let text = source
    function Host() {
      const [content, setContent] = useState(source)
      return <LaTeXMarkdown content={content} onContentChange={(next) => { text = next; setContent(next) }} />
    }
    render(<Host />)
    fireEvent.click(await screen.findByText("b"))
    const field = composerEditor("Block")
    expect(draftText(field)).toBe("- a\n- b")
    typeInto(field, "- a\n- b")
    pressKey(field, "Enter")
    expect(draftText(field)).toBe("- a\n- b\n- ")
    typeInto(field, "- a\n- b\n- c")
    expect(text).toBe(source)
    fireEvent.blur(field)
    expect(text).toBe(source.replace("- b", "- b\n- c"))

    fireEvent.click(await screen.findByText("One"))
    typeInto(composerEditor("Block"), "# Gone")
    pressKey(composerEditor("Block"), "Escape")
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(text).not.toContain("Gone")
  })

  it.each([
    ["writes into the paragraph, not an earlier heading with its text", "# T\n\n## Notes on tests\n\nNotes\n", ["# T\n\n## Notes on tests\n\nMy notes\n"]],
    ["writes nothing and stays open once the block is gone", "# T\n\nNotes on tests\n", []],
  ])("when the text changes under an open block, %s", async (_, changed, expected) => {
    const writes: string[] = []
    const markdown = (content: string) => <LaTeXMarkdown content={content} onContentChange={(next) => writes.push(next)} />
    const { rerender } = render(markdown("# T\n\nNotes\n"))
    fireEvent.click(await screen.findByText("Notes", { selector: "p" }))
    typeInto(composerEditor("Block"), "My notes")
    rerender(markdown(changed))
    fireEvent.blur(composerEditor("Block"))

    expect(writes).toEqual(expected)
    expect(screen.queryByRole("textbox", { name: "Block" }) !== null).toBe(expected.length === 0)
  })

  it("writes a block while it is typed, keeps the page still meanwhile and what was typed on Escape", async () => {
    let text = "# T\n\nNotes\n\nEnd\n"
    let change: (next: string) => void = () => {}
    function Host() {
      const [content, setContent] = useState(text)
      change = (next) => { text = next; setContent(next) }
      return <LaTeXMarkdown content={content} onContentChange={change} savesWhileTyping />
    }
    render(<Host />)
    fireEvent.click(await screen.findByText("Notes"))
    // An open fence would swallow the end of the text
    typeInto(composerEditor("Block"), "One\n\n```\ncode")
    await waitFor(() => expect(text).toBe("# T\n\nOne\n\n```\ncode\n\nEnd\n"))
    expect(screen.getByText("End", { selector: "p" })).toBeInTheDocument()
    // Another writer changes the text above; the next edit still lands in its own place
    act(() => change(text.replace("# T", "# Title")))
    typeInto(composerEditor("Block"), "One\n\nTwo")
    await waitFor(() => expect(text).toBe("# Title\n\nOne\n\nTwo\n\nEnd\n"))
    typeInto(composerEditor("Block"), "One\n\nThree")
    pressKey(composerEditor("Block"), "Escape")
    expect(text).toBe("# Title\n\nOne\n\nThree\n\nEnd\n")
    expect(await screen.findByText("Three", { selector: "p" })).toBeInTheDocument()
  })

  it("Escape keeps a block emptied while typing is saved empty, also when the host takes the key", async () => {
    let text = "One\n\nTwo\n"
    function Host() {
      const [content, setContent] = useState(text)
      return <LaTeXMarkdown content={content} onContentChange={(next) => { text = next; setContent(next) }} savesWhileTyping />
    }
    render(<Host />)
    fireEvent.click(await screen.findByText("Two"))
    typeInto(composerEditor("Block"), "")
    await act(() => new Promise((resolve) => { setTimeout(resolve, 300) }))
    expect(text).toContain("Two")
    fireEvent.keyDown(document.body, { key: "Escape" })
    expect(text).not.toContain("Two")
  })

  it("puts the cursor into the clicked formula, whose LaTeX shows while the others stay drawn", async () => {
    const { container } = render(<LaTeXMarkdown content={"a $x^2$ b $\\pi$ c"} onContentChange={() => {}} />)
    await waitFor(() => expect(container.querySelectorAll(".katex")).toHaveLength(2))
    fireEvent.click(container.querySelectorAll(".katex")[1])
    const field = composerEditor("Block")
    expect(draftCaret(field)).toBe("a $x^2$ b $\\pi".length)
    expect(field.querySelectorAll(".cm-liveMath")).toHaveLength(1)
    expect(field.querySelector(".cm-tex-command")?.textContent).toBe("\\pi")
  })

  it("never opens an editor in read-only markdown", async () => {
    render(<LaTeXMarkdown content={source} />)
    fireEvent.click(await screen.findByText("b"))
    expect(screen.queryByRole("textbox")).toBeNull()
  })

  it("lists the headings of a long text above it, without its title", async () => {
    render(<LaTeXMarkdown outline content={`${source}\n\n## Four`} />)
    expect(await screen.findByRole("navigation", { name: "Outline" })).toHaveTextContent(/^TwoThreeFour$/)
  })

  it("sorts a read-only table by its header and returns to the written order", async () => {
    render(<LaTeXMarkdown content={"| n |\n|---|\n| 10 |\n| 9 |\n| 11 |"} />)
    const rows = () => screen.getAllByRole("cell").map((cell) => cell.textContent).join()
    const press = () => fireEvent.click(screen.getByRole("button", { name: /^n/ }))
    await screen.findByRole("table")
    press()
    expect(rows()).toBe("9,10,11")
    press()
    expect(rows()).toBe("11,10,9")
    press()
    expect(rows()).toBe("10,9,11")
  })

  it.each([
    ["plain numbers", ["-10", "-2", "1", "3"]],
    ["mixed minus signs and currencies", ["\u2212$20", "$-10", "\u20135 €", "CHF -4", "-US$3", "+1", "$2"]],
  ])("sorts negative numbers by value: %s", async (_case, ascending) => {
    const written = [...ascending].reverse()
    const cells = written.map((cell) => `| ${cell.replaceAll("$", "\\$")} |`)
    render(<LaTeXMarkdown content={["| n |", "|---|", ...cells].join("\n")} />)
    const rows = () => screen.getAllByRole("cell").map((cell) => cell.textContent)
    await screen.findByRole("table")
    expect(rows()).toEqual(written)
    fireEvent.click(screen.getByRole("button", { name: /^n/ }))
    expect(rows()).toEqual(ascending)
  })
})

describe("LaTeXMarkdown checkboxes", () => {
  function boxes(content: string, onContentChange?: (next: string) => void) {
    const { container } = render(<LaTeXMarkdown content={content} onContentChange={onContentChange} />)
    return { container, inputs: [...container.querySelectorAll<HTMLInputElement>("input[type=checkbox]")] }
  }

  it.each([
    ["- ☐ open\n- ☑ done", [false, true]],
    ["- ⬜ open\n- ✅ done", [false, true]],
    ["☐ open\n☑️ done", [false, true]],
    ["| a |\n|---|\n| ☑ |", [true]],
    ["- ✅ fast\n- ❌ costly", []],
    ["It works ✅", []],
    ["`☐`", []],
  ])("shows box characters as read-only checkboxes: %j", (content, checked) => {
    const { inputs } = boxes(content)
    expect(inputs.map((input) => input.checked)).toEqual(checked)
    expect(inputs.every((input) => input.disabled)).toBe(true)
  })

  it("drops the box character and keeps the text", () => {
    expect(boxes("- ☐ **open** task").container.textContent?.trim()).toBe("open task")
  })

  it("leaves toggling of task items on the right line beside a box character", () => {
    const onContentChange = vi.fn()
    const { inputs } = boxes("- ☐ typed\n\ntext\n\n- [ ] task", onContentChange)
    expect(inputs.map((input) => input.disabled)).toEqual([true, false])
    fireEvent.click(inputs[1])
    expect(onContentChange).toHaveBeenCalledWith("- ☐ typed\n\ntext\n\n- [x] task")
  })

  it("leaves a box unticked whose edit the host did not take", () => {
    const { inputs } = boxes("- [ ] task", () => {})
    fireEvent.click(inputs[0])
    expect(inputs[0].checked).toBe(false)
  })

  it.each([
    ["* [ ] first\n\ntext\n\n- [ ] second", 0, "* [x] first\n\ntext\n\n- [ ] second"],
    ["```\n- [ ] example\n```\n\n- [ ] real", 0, "```\n- [ ] example\n```\n\n- [x] real"],
    ["1. [ ] one\n2. [X] two", 1, "1. [ ] one\n2. [ ] two"],
    ["> + [ ] quoted\n>   - [x] nested", 1, "> + [ ] quoted\n>   - [ ] nested"],
  ])("toggles the clicked task item: %j", (content, index, expected) => {
    const onContentChange = vi.fn()
    fireEvent.click(boxes(content, onContentChange).inputs[index])
    expect(onContentChange).toHaveBeenCalledExactlyOnceWith(expected)
  })
})

describe("LaTeXMarkdown links to headings", () => {
  const jumped: Element[] = []

  beforeEach(() => {
    jumped.length = 0
    vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (this: Element) { jumped.push(this) })
  })
  afterEach(() => { vi.restoreAllMocks() })

  async function clickLink(content: string) {
    render(<><LaTeXMarkdown content="# Setup" /><LaTeXMarkdown content={content} /></>)
    const link = await waitFor(() => screen.getByText("go"))
    return fireEvent.click(link)
  }

  it("jumps to the heading of its own text, not to an equal one elsewhere", async () => {
    expect(await clickLink("[go](#setup)\n\n## Setup")).toBe(false)
    expect(jumped.map((element) => element.tagName)).toEqual(["H2"])
  })

  it.each([
    ["punctuation and spaces", "[go](#whats-new-in-20)\n\n## What's new in 2.0?\n"],
    ["non-ASCII letters", "[go](#größe-über-alles)\n\n## Größe über alles\n"],
  ])("matches GitHub's slug: %s", async (_, content) => {
    await clickLink(content)
    expect(jumped).toHaveLength(1)
  })

  it("counts repeated headings", async () => {
    await clickLink("[go](#notes-1)\n\n## Notes\n\n### Notes\n")
    expect(jumped.map((element) => element.tagName)).toEqual(["H3"])
  })

  it("opens the toggle a heading is folded in", async () => {
    await clickLink("[go](#proof)\n\n<details><summary>More</summary>\n\n## Proof\n\n</details>\n")
    expect(jumped[0]?.closest("details")?.open).toBe(true)
  })

  it("leaves links that name nothing alone", async () => {
    await clickLink("[go](#nowhere)\n\n## Setup")
    expect(jumped).toHaveLength(0)
  })

  it("computes the outline as anchor links, repeated headings included", async () => {
    render(<LaTeXMarkdown outline content={"## One\n\n## Notes\n\n## Notes\n"} />)
    const nav = await screen.findByRole("navigation", { name: "Outline" })
    const links = [...nav.querySelectorAll("a")]
    expect(links.map((link) => link.getAttribute("href"))).toEqual(["#one", "#notes", "#notes-1"])
    fireEvent.click(links[2])
    expect(jumped).toEqual([screen.getAllByRole("heading", { name: "Notes" })[1]])
  })
})

describe("LaTeXMarkdown fenced code", () => {
  it.each([["python", "python"], ["yaml", "yaml"], ["c++", "c++"], ["dot", "dot"], ["{python}", "text"]])("shows a %s fence starting with a diagram keyword as code", async (language, label) => {
    const container = await renderMarkdown(`\`\`\`${language}\ngraph = {"a": 1}\n\`\`\``)
    await waitFor(() => expect(container.textContent).toBe(`${label}graph = {"a": 1}`))
  })
  it.each(["", "text", "mermaid", "Mermaid"])("draws a fence tagged %j that holds a diagram", async (language) => {
    const container = await renderMarkdown(`\`\`\`${language}\ngraph TD\n  a --> b\n\`\`\``)
    await waitFor(() => expect(container.querySelector("svg[aria-roledescription^='flowchart']")).not.toBeNull())
  })
})

describe("LaTeXMarkdown addresses", () => {
  const BLOCKED = "blocked"

  it("loads relative images from the document's folder through the file API, other images as they are", () => {
    const content = `<img src="images/sdf.png" alt="sdf"/> ![mesh](./mesh.png) ![remote](https://example.com/a.png)`
    const { container } = render(<LaTeXMarkdown content={content} imageDirectory="/home/me/nb" />)
    const sources = [...container.querySelectorAll("img")].map((image) => image.getAttribute("src"))

    expect(sources).toEqual([fileViewerRawUrl("/home/me/nb/images/sdf.png"), fileViewerRawUrl("/home/me/nb/./mesh.png"), "https://example.com/a.png"])
  })

  it.each([
    ["https://example.com/a", "https://example.com/a"],
    ["mailto:me@example.com", "mailto:me@example.com"],
    ["/chat?id=1", "/chat?id=1"],
    ["#setup", "#setup"],
    ["a.md", BLOCKED],
    ["./a.md", BLOCKED],
    ["../a.md", BLOCKED],
    ["?q", BLOCKED],
    ["//host/x", BLOCKED],
    ["/\\host", BLOCKED],
    ["\\\\host", BLOCKED],
    ["/&#9;/host", BLOCKED],
    ["javascript:alert(1)", BLOCKED],
    ["", BLOCKED],
  ])("without a folder, link to %j: %s", (address, expected) => {
    const { container } = render(<LaTeXMarkdown content={`<a href="${address}">text</a>`} />)
    const link = container.querySelector("a")

    if (expected === BLOCKED) {
      expect(link).toBeNull()
      expect(container.querySelector("span.text-gray-500[title^='Blocked URL: ']")?.textContent).toBe("text [blocked]")
      return
    }
    expect(link?.getAttribute("href")).toBe(expected)
    expect(link?.target).toBe("_blank")
    expect(link?.rel).toBe("noopener noreferrer")
  })

  it("checks links also where the images come from the document's folder", () => {
    const content = "[web](https://example.com) [file](other.md) ![mesh](mesh.png)"
    const { container } = render(<LaTeXMarkdown content={content} imageDirectory="/home/me/nb" />)

    const links = [...container.querySelectorAll("a")].map(({ textContent, target, rel }) => [textContent, target, rel])
    expect(links).toEqual([["web", "_blank", "noopener noreferrer"]])
    expect(container.querySelector("[title='Blocked URL: other.md']")?.textContent).toBe("file [blocked]")
    expect(container.querySelector("img")?.getAttribute("src")).toBe(fileViewerRawUrl("/home/me/nb/mesh.png"))
  })

  it.each(["id", "name"])("keeps an anchor with %s and no address as jump target, a stripped link without one is blocked", (attribute) => {
    const jumped: Element[] = []
    const scrolling = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (this: Element) { jumped.push(this) })
    const content = `<a ${attribute}="x">Install</a>\n\nTarget\n\n[go](#x) <a ${attribute}="y" href="javascript:alert(1)">run</a> <a href="javascript:alert(1)">stripped</a> <a ${attribute}="z" href="a.md">relative</a>`
    const { container } = render(<LaTeXMarkdown content={content} />)
    fireEvent.click(screen.getByText("go"))
    scrolling.mockRestore()

    expect(jumped).toEqual([container.querySelector(`a[${attribute}="user-content-x"]`)])
    expect(jumped[0]?.textContent).toBe("Install")
    const stripped = container.querySelector(`a[${attribute}="user-content-y"]`)
    expect(stripped?.textContent).toBe("run")
    expect(stripped?.hasAttribute("href")).toBe(false)
    const blocked = [...container.querySelectorAll("[title^='Blocked URL: ']")].map((link) => link.textContent)
    expect(blocked).toEqual(["stripped [blocked]", "relative [blocked]"])
  })

  it.each([
    ["https://example.com/a.png", "https://example.com/a.png"],
    ["http://example.com/a.png", "http://example.com/a.png"],
    ["/mineru/a.png", `${apiRoot()}/mineru/a.png`],
    ["mailto:me@example.com", BLOCKED],
    ["data:image/png;base64,AAAA", BLOCKED],
    ["#setup", BLOCKED],
    ["a.png", BLOCKED],
    ["./a.png", BLOCKED],
    ["../a.png", BLOCKED],
    ["?q", BLOCKED],
    ["//host/x.png", BLOCKED],
    ["/\\host/x.png", BLOCKED],
    ["", BLOCKED],
  ])("without a folder, image at %j: %s", (address, expected) => {
    const { container } = render(<LaTeXMarkdown content={`<img src="${address}" alt="mesh">`} />)

    expect(container.querySelector("img")?.getAttribute("src") ?? BLOCKED).toBe(expected)
    if (expected === BLOCKED) expect(container.querySelector("span.bg-gray-200")?.textContent).toBe("[Image blocked: mesh]")
  })

  it.each([
    ["data:image/png;base64,AAAA", "data:image/png;base64,AAAA"],
    ["data:image/svg+xml;base64,AAAA", BLOCKED],
  ])("showing data images, image at %j: %s", (address, expected) => {
    const { container } = render(<LaTeXMarkdown showsDataImages content={`![mesh](${address})`} />)

    expect(container.querySelector("img")?.getAttribute("src") ?? BLOCKED).toBe(expected)
  })

  it("showing data images, still blocks a data address in a link", () => {
    const { container } = render(<LaTeXMarkdown showsDataImages content={'<a href="data:image/png;base64,AAAA">run</a>'} />)

    expect(container.querySelector("a[href]")).toBeNull()
  })

  it("drops a set of images that names another host", () => {
    const { container } = render(<LaTeXMarkdown content={`<picture><source srcset="/a.png 1x, //host/b.png 2x"><img src="/a.png"></picture>`} />)
    expect(container.querySelector("img")).not.toBeNull()
    expect(container.innerHTML).not.toContain("//host")
  })

  it("keeps a link and an image that are still being written", () => {
    const link = render(<LaTeXMarkdown streaming content="[text](https://exa" />).container
    expect(link.querySelector("a")?.textContent).toBe("text")
    const image = render(<LaTeXMarkdown streaming content="![mesh](https://exa" />).container
    expect(image.textContent).not.toContain("blocked")
  })
})
