import katex from "katex"
import { useState } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"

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
    const draw = vi.spyOn(katex, "renderToString")
    const content = Array.from({ length: MORE_FORMULAS_THAN_CACHED }, (_, index) => `$g_{${index}}$`).join(" ")
    const { container, rerender } = render(<LaTeXMarkdown content={content} streaming />)
    await waitFor(() => expect(container.querySelectorAll(".katex")).toHaveLength(MORE_FORMULAS_THAN_CACHED))
    rerender(<LaTeXMarkdown content={`${content} grown`} streaming />)
    await waitFor(() => expect(container.textContent).toContain("grown"))
    expect(draw).toHaveBeenCalledTimes(MORE_FORMULAS_THAN_CACHED)
  })
})

describe("LaTeXMarkdown end of a stream", () => {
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
    const withoutSpaceBetweenBlocks = (root: HTMLElement) => root.innerHTML.replaceAll(">\n<", "><")
    expect(withoutSpaceBetweenBlocks(container)).toBe(withoutSpaceBetweenBlocks(fresh))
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
    const field = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Block" })
    expect(field.value).toBe("- a\n- b")
    fireEvent.keyDown(field, { key: "Enter" })
    expect(field.value).toBe("- a\n- b\n- ")
    fireEvent.change(field, { target: { value: "- a\n- b\n- c" } })
    fireEvent.blur(field)
    expect(text).toBe(source.replace("- b", "- b\n- c"))

    fireEvent.click(await screen.findByText("One"))
    fireEvent.change(screen.getByRole("textbox", { name: "Block" }), { target: { value: "# Gone" } })
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Block" }), { key: "Escape" })
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(text).not.toContain("Gone")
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
})
