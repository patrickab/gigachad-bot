// Editing a text in place: when it is saved, discarded or kept open.
import { describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { InlineText } from "../InlineText"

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
    expect(onSave).toHaveBeenCalledWith("New", "")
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

  it.each([
    { typed: "typed", saved: [["typed", ""]] },
    { typed: "Old", saved: [] },
  ])("keeps \"$typed\" in an open editor while the value changes, and saves only what was changed", async ({ typed, saved }) => {
    const onSave = vi.fn().mockResolvedValue(true)
    const { rerender } = render(<InlineText value="Old" label="Title" onSave={onSave} />)
    fireEvent.click(screen.getByRole("button", { name: "Title" }))
    fireEvent.change(editor(), { target: { value: typed } })
    rerender(<InlineText value="Newer" label="Title" onSave={onSave} />)
    expect(editor().value).toBe(typed)
    await press("Enter")
    expect(onSave.mock.calls).toEqual(saved)
  })

  it("keeps Shift+Enter as a newline in multiline", async () => {
    const onSave = vi.fn().mockResolvedValue(true)
    render(<InlineText value="a" label="Title" multiline onSave={onSave} />)
    fireEvent.click(screen.getByRole("button", { name: "Title" }))
    await press("Enter", true)
    expect(onSave).not.toHaveBeenCalled()
    fireEvent.change(editor(), { target: { value: "a\nb" } })
    await press("Enter")
    expect(onSave).toHaveBeenCalledWith("a\nb", "")
  })

  it("starts focused and stays open when the save is refused", async () => {
    const onSave = vi.fn().mockResolvedValue(false)
    const onDone = vi.fn()
    render(<InlineText value="" label="Title" startEditing onSave={onSave} onDone={onDone} />)
    expect(document.activeElement).toBe(editor())
    fireEvent.change(editor(), { target: { value: "x" } })
    await press("Enter")
    expect(onSave).toHaveBeenCalledWith("x", "")
    expect(editor().value).toBe("x")
    expect(onDone).not.toHaveBeenCalled()
  })

  describe("InlineText rendered with withReason and a mocked onSave", () => {
    const reasonInput = () => screen.getByRole("textbox", { name: "Reason" }) as HTMLInputElement

    function renderOpen(onSave = vi.fn().mockResolvedValue(true)) {
      render(<><InlineText value="Old" label="Title" withReason onSave={onSave} /><button>outside</button></>)
      fireEvent.click(screen.getByRole("button", { name: "Title" }))
      return onSave
    }

    it("does not save when focus moves to the Reason input, then saves value and reason on Enter there", async () => {
      const onSave = renderOpen()
      fireEvent.change(editor(), { target: { value: "New" } })
      await act(async () => { fireEvent.blur(editor(), { relatedTarget: reasonInput() }) })
      expect(onSave).not.toHaveBeenCalled()
      fireEvent.change(reasonInput(), { target: { value: "why" } })
      await act(async () => { fireEvent.keyDown(reasonInput(), { key: "Enter" }) })
      expect(onSave).toHaveBeenCalledTimes(1)
      expect(onSave).toHaveBeenCalledWith("New", "why")
      expect(screen.queryByRole("textbox")).toBeNull()
    })

    it("saves with an empty reason when focus leaves the editor", async () => {
      const onSave = renderOpen()
      fireEvent.change(editor(), { target: { value: "New" } })
      await act(async () => { fireEvent.blur(editor(), { relatedTarget: screen.getByRole("button", { name: "outside" }) }) })
      expect(onSave).toHaveBeenCalledWith("New", "")
    })

    it.each(["Enter", "Escape"])("ends editing without saving the unchanged value on %s in the Reason input", async (key) => {
      const onSave = renderOpen()
      fireEvent.change(reasonInput(), { target: { value: "why" } })
      await act(async () => { fireEvent.keyDown(reasonInput(), { key }) })
      expect(onSave).not.toHaveBeenCalled()
      expect(screen.queryByRole("textbox")).toBeNull()
    })
  })
})
