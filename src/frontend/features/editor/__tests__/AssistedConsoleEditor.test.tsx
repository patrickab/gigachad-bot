// Line numbers and the inline edit split hold under wrapping: each line of the text is one element that carries its own
// number, and Ctrl+I splits the text at a line, never at a pixel height. jsdom has no layout, so no positions are checked.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, expect, it, vi } from "vitest"
import { AssistedConsoleEditor } from "../AssistedConsoleEditor"

const WRAPPING_PARAGRAPH = "a paragraph wider than the pane ".repeat(20)
const LINES = ["# Title", "", WRAPPING_PARAGRAPH, "selected line", "after", "last"]
const TEXT = LINES.join("\n")

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn() })
afterEach(cleanup)

/** The text of each numbered line element, per editor, once the highlighter's markup has replaced the plain one. */
async function highlightedLines(container: HTMLElement): Promise<string[][]> {
  const editors = () => [...container.querySelectorAll(".shiki-wrapper")]
  await waitFor(() => expect(editors().every((editor) => editor.querySelector("pre span[style]"))).toBe(true))
  return editors().map((editor) => [...editor.querySelectorAll(".line")].map((line) => line.textContent ?? ""))
}

it("splits the text after the selection's last line around the edit panel, numbering each line on its element", async () => {
  const { container } = render(<AssistedConsoleEditor value={TEXT} onChange={() => {}} language="markdown" model="model" />)
  expect(await highlightedLines(container)).toEqual([LINES])

  const textarea = screen.getByRole<HTMLTextAreaElement>("textbox")
  const selectionStart = TEXT.indexOf("selected")
  textarea.setSelectionRange(selectionStart, selectionStart + "selected".length)
  fireEvent.keyDown(textarea, { key: "i", ctrlKey: true })

  const [above, panelInput, below] = screen.getAllByRole<HTMLInputElement>("textbox")
  expect(panelInput.placeholder).toBe("Describe the edit…")
  expect(above.value).toBe(LINES.slice(0, 4).join("\n"))
  expect(below.value).toBe(LINES.slice(4).join("\n"))
  expect(await highlightedLines(container)).toEqual([LINES.slice(0, 4), LINES.slice(4)])

  const lowerBackdrop = container.querySelectorAll<HTMLElement>(".shiki-wrapper")[1]
  expect(lowerBackdrop.style.counterReset).toBe("console-line 4")
})
