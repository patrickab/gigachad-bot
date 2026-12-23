// @vitest-environment jsdom
import { cleanup, fireEvent, render } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"

afterEach(cleanup)

const Code = () => null

function boxes(content: string, onContentChange?: (next: string) => void) {
  const { container } = render(<LaTeXMarkdown content={content} onContentChange={onContentChange} />)
  return { container, inputs: [...container.querySelectorAll<HTMLInputElement>("input[type=checkbox]")] }
}

describe("box characters", () => {
  it.each([
    ["- ☐ open\n- ☑ done", [false, true]],
    ["- ⬜ open\n- ✅ done", [false, true]],
    ["☐ open\n☑️ done", [false, true]],
    ["| a |\n|---|\n| ☑ |", [true]],
    ["- ✅ fast\n- ❌ costly", []],
    ["It works ✅", []],
    ["`☐`", []],
  ])("%j", (content, checked) => {
    const { inputs } = boxes(content)
    expect(inputs.map((input) => input.checked)).toEqual(checked)
    expect(inputs.every((input) => input.disabled)).toBe(true)
  })

  it("drops the character and keeps the text", () => {
    expect(boxes("- ☐ **open** task").container.textContent?.trim()).toBe("open task")
  })

  it("leaves toggling of task items on the right line", () => {
    const onContentChange = vi.fn()
    const { inputs } = boxes("- ☐ typed\n\ntext\n\n- [ ] task", onContentChange)
    expect(inputs.map((input) => input.disabled)).toEqual([true, false])
    fireEvent.click(inputs[1])
    expect(onContentChange).toHaveBeenCalledWith("- ☐ typed\n\ntext\n\n- [x] task")
  })
})

describe("task items", () => {
  it.each([
    ["* [ ] first\n\ntext\n\n- [ ] second", 0, "* [x] first\n\ntext\n\n- [ ] second"],
    ["```\n- [ ] example\n```\n\n- [ ] real", 0, "```\n- [ ] example\n```\n\n- [x] real"],
    ["1. [ ] one\n2. [X] two", 1, "1. [ ] one\n2. [ ] two"],
    ["> + [ ] quoted\n>   - [x] nested", 1, "> + [ ] quoted\n>   - [ ] nested"],
  ])("toggles the clicked one: %j", (content, index, expected) => {
    const onContentChange = vi.fn()
    fireEvent.click(boxes(content, onContentChange).inputs[index])
    expect(onContentChange).toHaveBeenCalledExactlyOnceWith(expected)
  })
})
