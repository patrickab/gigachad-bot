import { fireEvent, render } from "@testing-library/react"
import { beforeAll, describe, expect, it, vi } from "vitest"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { selectionToMarkdown } from "@/components/content/markdown/selectionToMarkdown"
import { loadKatex } from "@/components/content/markdown/katex"

// Drawn at once in these tests: KaTeX otherwise loads with the first formula
beforeAll(async () => { await loadKatex() })

/** Render `content`, select `target` (or everything) and return the markdown a copy would produce. */
function copiedMarkdown(content: string, selector?: string): string | null {
  const { container } = render(<LaTeXMarkdown content={content} />)
  const root = container.firstElementChild as HTMLElement
  const range = document.createRange()
  if (selector) range.selectNodeContents(root.querySelector(selector)!)
  else range.selectNodeContents(root)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)
  return selectionToMarkdown(selection, root)
}

describe("selectionToMarkdown", () => {
  it("restores the heading level of a selected heading", () => {
    expect(copiedMarkdown("## Key intuition\n\nbody", "h2")).toBe("## Key intuition")
  })

  it("restores bold text selected on its own", () => {
    expect(copiedMarkdown("a **bold** word", "strong")).toBe("**bold**")
  })

  it("returns the full LaTeX source of inline and display math", () => {
    expect(copiedMarkdown(String.raw`Rule $\theta_{t+1}$ here`, ".katex")).toBe(String.raw`$\theta_{t+1}$`)
    expect(copiedMarkdown("$$\nE = mc^2\n$$", ".katex-display")).toBe("$$\nE = mc^2\n$$")
  })

  it("keeps list structure and code fences across a multi-block selection", () => {
    const markdown = copiedMarkdown("- one\n- two\n\n```python\nprint(1)\n```")
    expect(markdown).toBe("- one\n- two\n\n```python\nprint(1)\n```")
  })

  it("keeps the number of a selected ordered list item", () => {
    expect(copiedMarkdown("1. a\n2. b\n3. c", "li:nth-child(2)")).toBe("2. b")
  })

  it("returns plain text unchanged for a plain selection", () => {
    expect(copiedMarkdown("snake_case and 2 * 3", "p")).toBe("snake_case and 2 * 3")
  })
})

describe("copying from a rendered message", () => {
  /** What a copy puts on the clipboard for a selection between two nodes. */
  function copyBetween(start: Node, end: Node): string | undefined {
    const range = document.createRange()
    range.setStart(start, 0)
    range.setEnd(end, end.nodeType === Node.TEXT_NODE ? 1 : end.childNodes.length)
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(range)
    const setData = vi.fn()
    fireEvent.copy(start.nodeType === Node.TEXT_NODE ? start.parentElement! : start as Element, { clipboardData: { setData } })
    return setData.mock.calls[0]?.[1]
  }

  it("takes a formula whole when the selection starts or ends inside it", () => {
    const { container } = render(<LaTeXMarkdown content={"needs $h^2/2$ here and $x_1$ there"} />)
    const [first, last] = [...container.querySelectorAll(".katex-html")].map((formula) => {
      let leaf: Node = formula.querySelector(".mord.mathnormal")!
      while (leaf.firstChild) leaf = leaf.firstChild
      return leaf
    })
    expect(copyBetween(first, last)).toBe("$h^2/2$ here and $x_1$")
  })

  it("keeps the markdown of a selection across messages, without the interface between them", () => {
    const { container } = render(
      <section>
        <button>Copy</button>
        <LaTeXMarkdown content={"## One\n\n$a^2$"} />
        <details><summary>Reasoning</summary>hidden</details>
        <LaTeXMarkdown content={"**two**"} />
      </section>,
    )
    expect(copyBetween(container.firstElementChild!, container.firstElementChild!)).toBe("## One\n\n$a^2$\n\n**two**")
  })

  it("leaves a selection without rendered markdown to the browser", () => {
    const { container } = render(<div><p>plain</p><LaTeXMarkdown content="text" /></div>)
    expect(copyBetween(container.querySelector("p")!, container.querySelector("p")!)).toBeUndefined()
  })

  it("keeps toggles, tasks and the header of a cut table", () => {
    const { container } = render(<LaTeXMarkdown content={"| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\n- [x] done\n\n<details>\n<summary>More</summary>\n\n$x$\n\n</details>\n\nend"} />)
    const row = container.querySelectorAll("tbody tr")[1]
    expect(copyBetween(row, container.querySelector("[data-markdown-root] > div")!))
      .toBe("| a | b |\n| --- | --- |\n| 3 | 4 |\n\n- [x] done\n\n<details>\n<summary>More</summary>\n\n$x$\n\n</details>\n\nend")
  })

  it("copies the exact source when the whole message is selected", () => {
    const content = "First _paragraph_.\n\n* item"
    const { container } = render(<LaTeXMarkdown content={content} />)
    const root = container.firstElementChild as HTMLElement
    const range = document.createRange()
    range.selectNodeContents(root)
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(range)
    const setData = vi.fn()

    fireEvent.copy(root, { clipboardData: { setData } })

    expect(setData).toHaveBeenCalledWith("text/plain", content)
  })
})
