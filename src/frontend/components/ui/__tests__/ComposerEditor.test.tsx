// Tests the composer editor with its extensions wired in, through a minimal owner like the composers: one editor across
// edits, one-step undo of pairing and wrapping, line breaks and list continuation, submit keys, the owner's keys before
// it, and command tokens from `commandNames`.
import { useState } from "react"
import { cleanup, render } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ComposerEditor } from "@/components/ui/ComposerEditor"
import { composerEditor, draftText, pressKey, selectRange, typeInto, typeKeys } from "./composerDriver"

interface OwnerProps {
  /** The draft at start, outside the undo history. */
  draft?: string
  onSend?: (text: string) => void
  /** Like an open completion menu: takes Enter before the editor's own keys. */
  menuTakesEnter?: () => void
  commandNames?: readonly string[]
}

function Owner({ draft = "", onSend = () => {}, menuTakesEnter, commandNames }: OwnerProps) {
  const [value, setValue] = useState(draft)
  const takeEnter = (event: KeyboardEvent) => {
    const isMenuEnter = menuTakesEnter !== undefined && event.key === "Enter" && !event.ctrlKey && !event.altKey
    if (isMenuEnter) menuTakesEnter()
    return isMenuEnter
  }
  return (
    <ComposerEditor
      label="Message"
      value={value}
      onChange={setValue}
      onSubmit={() => onSend(value)}
      onKeyDown={takeEnter}
      commandNames={commandNames}
    />
  )
}

const undo = (editor: HTMLElement) => pressKey(editor, "z", { ctrlKey: true })

describe("composer editing", () => {
  afterEach(cleanup)

  it("keeps one editor while the text changes", () => {
    render(<Owner />)
    const editor = composerEditor("Message")

    for (const text of ["h", "he", "hel", "hell"]) typeInto(editor, text)

    expect(composerEditor("Message")).toBe(editor)
    expect(draftText(editor)).toBe("hell")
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

  it("undoes a pairing in one step", () => {
    render(<Owner draft="call " />)
    const editor = composerEditor("Message")

    typeKeys(editor, "(")
    expect(draftText(editor)).toBe("call ()")

    undo(editor)
    expect(draftText(editor)).toBe("call ")
  })

  it("undoes a wrap in one step", () => {
    render(<Owner draft="a word" />)
    const editor = composerEditor("Message")
    selectRange(editor, 2, 6)

    typeKeys(editor, "*")
    expect(draftText(editor)).toBe("a *word*")

    undo(editor)
    expect(draftText(editor)).toBe("a word")
  })

  it.each([
    ["a `-` item", "- first", "- first\n- "],
    ["a numbered item", "1. first", "1. first\n2. "],
    ["an empty item, which ends the list", "- first\n- ", "- first\n"],
    ["plain text", "first", "first\n"],
    ["a code block", "```\n- first", "```\n- first\n"],
  ])("breaks the line on Shift+Enter in %s", (_name, draft, expected) => {
    render(<Owner draft={draft} />)
    const editor = composerEditor("Message")

    pressKey(editor, "Enter", { shiftKey: true })

    expect(draftText(editor)).toBe(expected)
  })

  it("sends on Enter without breaking the line", () => {
    const onSend = vi.fn()
    render(<Owner draft="- first" onSend={onSend} />)
    const editor = composerEditor("Message")

    pressKey(editor, "Enter")

    expect(onSend).toHaveBeenCalledWith("- first")
    expect(draftText(editor)).toBe("- first")
  })

  it("lets an open completion menu take Enter before list continuation", () => {
    const applySuggestion = vi.fn()
    render(<Owner draft="- see @a" menuTakesEnter={applySuggestion} />)
    const editor = composerEditor("Message")

    pressKey(editor, "Enter")

    expect(applySuggestion).toHaveBeenCalledOnce()
    expect(draftText(editor)).toBe("- see @a")
  })

  it("sends the exact typed markdown on Ctrl+Enter from a list item", () => {
    const onSend = vi.fn()
    render(<Owner onSend={onSend} />)
    const editor = composerEditor("Message")
    const markdown = "Steps:\n- run `make`\n- check $x$"
    typeInto(editor, markdown)

    pressKey(editor, "Enter", { ctrlKey: true })

    expect(onSend).toHaveBeenCalledWith(markdown)
    expect(draftText(editor)).toBe(markdown)
  })

  it("shows a passed command name as a command token", () => {
    render(<Owner commandNames={["compact"]} />)
    const editor = composerEditor("Message")

    typeInto(editor, "/compact now /other")

    const commandTokens = [...editor.querySelectorAll(".cm-composer-command")].map((token) => token.textContent)
    expect(commandTokens).toEqual(["/compact"])
  })
})
