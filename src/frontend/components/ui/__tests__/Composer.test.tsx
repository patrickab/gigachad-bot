// Tests of the composer's draft editor: one editor across edits, and its line-break and submit keys.
import { useState } from "react"
import { render } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { ComposerEditor } from "@/components/ui/ComposerEditor"
import { composerEditor, draftText, pressKey, typeInto } from "./composerDriver"

function Draft({ onSubmit = () => {} }: { onSubmit?: () => void }) {
  const [value, setValue] = useState("")
  return <ComposerEditor label="Message" value={value} onChange={setValue} onSubmit={onSubmit} />
}

it("keeps one editor while the text changes", () => {
  render(<Draft />)
  const editor = composerEditor("Message")

  for (const text of ["h", "he", "hel", "hell"]) typeInto(editor, text)

  expect(composerEditor("Message")).toBe(editor)
  expect(draftText(editor)).toBe("hell")
})

it("inserts a line break on Shift+Enter, submits on Enter, Ctrl+Enter and Alt+Enter", () => {
  const onSubmit = vi.fn()
  render(<Draft onSubmit={onSubmit} />)
  const editor = composerEditor("Message")
  typeInto(editor, "a")

  pressKey(editor, "Enter", { shiftKey: true })
  pressKey(editor, "Enter", { shiftKey: true })
  expect(draftText(editor)).toBe("a\n\n")
  expect(onSubmit).not.toHaveBeenCalled()

  pressKey(editor, "Enter")
  pressKey(editor, "Enter", { ctrlKey: true })
  pressKey(editor, "Enter", { altKey: true })
  expect(onSubmit).toHaveBeenCalledTimes(3)
  expect(draftText(editor)).toBe("a\n\n")
})
