// Tests the composer editor through a minimal owner that holds its draft.
import { useState } from "react"
import { render } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ComposerEditor } from "@/components/ui/ComposerEditor"
import { composerEditor, draftCaret, draftText, pressKey, typeInto } from "./composerDriver"

interface OwnerProps {
  draft?: string
  onSend?: (text: string) => void
  commandNames?: readonly string[]
  label?: string
  placeholder?: string
  disabled?: boolean
}

function Owner({ draft = "", onSend = () => {}, commandNames, label = "Message", placeholder, disabled }: OwnerProps) {
  const [value, setValue] = useState(draft)
  return (
    <ComposerEditor
      label={label}
      placeholder={placeholder}
      disabled={disabled}
      value={value}
      onChange={setValue}
      onSubmit={() => onSend(value)}
      commandNames={commandNames}
    />
  )
}

const undo = (editor: HTMLElement) => pressKey(editor, "z", { ctrlKey: true })

describe("composer editing", () => {
  it("keeps text, caret and undo when its props change while a draft is written", () => {
    const { rerender } = render(<Owner draft="kept " placeholder="Ask the first model" />)
    const editor = composerEditor("Message")
    typeInto(editor, "kept - see $x^2$", 7)

    rerender(<Owner placeholder="Ask the second model" commandNames={["compact"]} label="Second message" disabled />)
    rerender(<Owner placeholder="Ask the second model" commandNames={["compact"]} label="Second message" />)

    expect(composerEditor("Second message")).toBe(editor)
    expect(draftText(editor)).toBe("kept - see $x^2$")
    expect(draftCaret(editor)).toBe(7)
    undo(editor)
    expect(draftText(editor)).toBe("kept ")
    undo(editor)
    expect(draftText(editor)).toBe("kept ")
  })

  it("inserts a line break on Shift+Enter, submits on Enter, Ctrl+Enter and Alt+Enter", () => {
    const onSend = vi.fn()
    render(<Owner onSend={onSend} />)
    const editor = composerEditor("Message")
    typeInto(editor, "a")

    pressKey(editor, "Enter", { shiftKey: true })
    pressKey(editor, "Enter", { shiftKey: true })
    expect(draftText(editor)).toBe("a\n\n")
    expect(onSend).not.toHaveBeenCalled()

    pressKey(editor, "Enter")
    pressKey(editor, "Enter", { ctrlKey: true })
    pressKey(editor, "Enter", { altKey: true })
    expect(onSend).toHaveBeenCalledTimes(3)
    expect(draftText(editor)).toBe("a\n\n")
  })

  it("continues a list on Shift+Enter", () => {
    render(<Owner draft="- first" />)
    const editor = composerEditor("Message")

    pressKey(editor, "Enter", { shiftKey: true })

    expect(draftText(editor)).toBe("- first\n- ")
  })

  it("sends on Enter without breaking the line", () => {
    const onSend = vi.fn()
    render(<Owner draft="- first" onSend={onSend} />)
    const editor = composerEditor("Message")

    pressKey(editor, "Enter")

    expect(onSend).toHaveBeenCalledWith("- first")
    expect(draftText(editor)).toBe("- first")
  })

  it("shows a passed command name as a command token", () => {
    render(<Owner commandNames={["compact"]} />)
    const editor = composerEditor("Message")

    typeInto(editor, "/compact now /other")

    const commandTokens = [...editor.querySelectorAll(".cm-composer-command")].map((token) => token.textContent)
    expect(commandTokens).toEqual(["/compact"])
  })
})
