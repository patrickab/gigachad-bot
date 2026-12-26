// Which language a fenced code block of the shared markdown display is shown in.
import { describe, expect, it } from "vitest"
import { render, waitFor } from "@testing-library/react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"

async function shownLanguage(fence: string, code: string): Promise<string | null> {
  const { container } = render(<LaTeXMarkdown content={`\`\`\`${fence}\n${code}\n\`\`\``} />)
  const block = await waitFor(() => {
    const element = container.querySelector("[data-code-language]")
    expect(element).not.toBeNull()
    return element!
  })
  return block.getAttribute("data-code-language")
}

describe("LaTeXMarkdown code fences", () => {
  it.each([
    ["c++", "std::cout;"],
    ["python", "graph = {}"],
    ["dot", "graph G { a -- b }"],
  ])("shows a %s fence as code of that language", async (language, code) => {
    expect(await shownLanguage(language, code)).toBe(language)
  })
})
