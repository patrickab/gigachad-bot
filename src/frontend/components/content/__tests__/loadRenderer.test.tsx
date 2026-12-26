// `LaTeXMarkdown` without its renderer imported: plain text at first, the drawn markdown once the renderer loaded.
import { render, screen } from "@testing-library/react"
import { expect, it } from "vitest"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"

it("shows the source until the renderer is there, then the drawn text, and draws the next one at once", async () => {
  const { container } = render(<LaTeXMarkdown content="a **bold** word" />)
  expect(container).toHaveTextContent("a **bold** word")

  expect((await screen.findByText("bold")).tagName).toBe("STRONG")
  expect(container).toHaveTextContent("a bold word")

  render(<LaTeXMarkdown content="*next*" />)
  expect(screen.getByText("next").tagName).toBe("EM")
})
