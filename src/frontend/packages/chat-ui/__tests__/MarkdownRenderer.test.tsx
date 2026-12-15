import { describe, expect, it } from "vitest"
import { render, waitFor } from "@testing-library/react"
import { MarkdownRenderer } from "../src/MarkdownRenderer.tsx"
import type { CodeRenderers } from "../src/components.tsx"

async function renderMarkdown(content: string): Promise<HTMLElement> {
  const { container } = render(<MarkdownRenderer content={content} codeRenderers={{} as CodeRenderers} />)
  await waitFor(() => expect(container.querySelector("[data-markdown-root] > *")).not.toBeNull())
  return container
}

describe("MarkdownRenderer angle brackets", () => {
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

describe("MarkdownRenderer dollars", () => {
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
