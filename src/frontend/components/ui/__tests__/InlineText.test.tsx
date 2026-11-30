import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { InlineText } from "../InlineText"

afterEach(cleanup)

const editor = () => screen.getByRole("textbox", { name: "Title" }) as HTMLInputElement

async function press(key: string, shiftKey = false) {
  await act(async () => { fireEvent.keyDown(editor(), { key, shiftKey }) })
}

describe("InlineText", () => {
  it("saves the typed text on Enter and closes", async () => {
    const onSave = vi.fn().mockResolvedValue(true)
    const onDone = vi.fn()
    render(<InlineText value="Old" label="Title" onSave={onSave} onDone={onDone} />)
    fireEvent.click(screen.getByRole("button", { name: "Title" }))
    fireEvent.change(editor(), { target: { value: "New" } })
    await press("Enter")
    expect(onSave).toHaveBeenCalledTimes(1)
    expect(onSave).toHaveBeenCalledWith("New")
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(onDone).toHaveBeenCalledTimes(1)
  })

  it.each([
    ["Esc after an edit", "New", "Escape"],
    ["Enter on the unchanged value", "Old", "Enter"],
  ])("does not save on %s", async (_case, typed, key) => {
    const onSave = vi.fn().mockResolvedValue(true)
    const onDone = vi.fn()
    render(<InlineText value="Old" label="Title" onSave={onSave} onDone={onDone} />)
    fireEvent.click(screen.getByRole("button", { name: "Title" }))
    fireEvent.change(editor(), { target: { value: typed } })
    await press(key)
    expect(onSave).not.toHaveBeenCalled()
    expect(screen.getByRole("button", { name: "Title" }).textContent).toBe("Old")
    expect(onDone).toHaveBeenCalledTimes(1)
  })

  it("keeps Shift+Enter as a newline in multiline", async () => {
    const onSave = vi.fn().mockResolvedValue(true)
    render(<InlineText value="a" label="Title" multiline onSave={onSave} />)
    fireEvent.click(screen.getByRole("button", { name: "Title" }))
    await press("Enter", true)
    expect(onSave).not.toHaveBeenCalled()
    fireEvent.change(editor(), { target: { value: "a\nb" } })
    await press("Enter")
    expect(onSave).toHaveBeenCalledWith("a\nb")
  })

  it("starts focused and stays open when the save is refused", async () => {
    const onSave = vi.fn().mockResolvedValue(false)
    const onDone = vi.fn()
    render(<InlineText value="" label="Title" startEditing onSave={onSave} onDone={onDone} />)
    expect(document.activeElement).toBe(editor())
    fireEvent.change(editor(), { target: { value: "x" } })
    await press("Enter")
    expect(onSave).toHaveBeenCalledWith("x")
    expect(editor().value).toBe("x")
    expect(onDone).not.toHaveBeenCalled()
  })
})
