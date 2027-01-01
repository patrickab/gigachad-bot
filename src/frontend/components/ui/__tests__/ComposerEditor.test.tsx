// Tests the composer editor through a minimal owner that holds its draft.
import { createRef, useState } from "react"
import { act, fireEvent, render } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ComposerEditor, type ComposerEditorHandle } from "@/components/ui/ComposerEditor"
import { composerEditor, draftCaret, draftText, pressKey, typeInto, typeKeys, updateByItself } from "./composerDriver"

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

const HAND_GAP_MS = 100
const BURST_GAP_MS = 6

interface TypedEditor {
  editor: HTMLElement
  handle: ComposerEditorHandle
  unmount: () => void
}

interface BurstCase {
  name: string
  /** Already in the editor, all of it selected. */
  selected?: string
  keys: string
  then?: (typed: TypedEditor) => void
  /** Typed after `then`, as fast as `keys`. */
  laterKeys?: string
}

const nextFrame = () => act(() => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())))

/** What is left of typing `burst` with this gap between the keys: in the editor, and with its owner. */
async function typed({ selected = "", keys, then, laterKeys = "" }: BurstCase, gapMs: number) {
  const owner = { draft: selected, caret: 0, sent: [] as string[] }
  const handle = createRef<ComposerEditorHandle>()
  const { unmount } = render(
    <ComposerEditor
      ref={handle}
      value={selected}
      onChange={(draft, caret) => Object.assign(owner, { draft, caret })}
      onSubmit={() => owner.sent.push(owner.draft)}
    />,
  )
  const editor = composerEditor()
  if (selected) pressKey(editor, "a", { ctrlKey: true })
  typeKeys(editor, keys, gapMs)
  then?.({ editor, handle: handle.current!, unmount })
  if (!editor.isConnected) return { owner }
  typeKeys(editor, laterKeys, gapMs)
  await nextFrame()
  const result = { owner, text: draftText(editor), caret: draftCaret(editor) }
  unmount()
  return result
}

describe("a burst of keys", () => {
  it.each<BurstCase>([
    { name: "nothing", keys: "read the Module again" },
    { name: "Enter", keys: "send this", then: ({ editor }) => pressKey(editor, "Enter") },
    { name: "Ctrl+Enter", keys: "send this", then: ({ editor }) => pressKey(editor, "Enter", { ctrlKey: true }) },
    { name: "Alt+Enter", keys: "send this", then: ({ editor }) => pressKey(editor, "Enter", { altKey: true }) },
    { name: "Shift+Enter in a list and more keys", keys: "- first", then: ({ editor }) => pressKey(editor, "Enter", { shiftKey: true }), laterKeys: "second" },
    { name: "Tab in a list", keys: "- first", then: ({ editor }) => pressKey(editor, "Tab") },
    { name: "Backspace and more keys", keys: "wrong", then: ({ editor }) => pressKey(editor, "Backspace"), laterKeys: "k and more" },
    { name: "an arrow and more keys", keys: "(inside", then: ({ editor }) => pressKey(editor, "ArrowRight"), laterKeys: " outside" },
    { name: "undo", keys: "take this back", then: ({ editor }) => undo(editor) },
    { name: "a paste", keys: "before ", then: ({ editor }) => fireEvent.paste(editor, { clipboardData: { getData: () => "pasted", files: [], types: ["text/plain"] } }), laterKeys: " after" },
    { name: "a replacement", keys: "/comp", then: ({ handle }) => act(() => handle.replace(0, 5, "/compact ", 9)) },
    { name: "a text from outside and more keys", keys: "typed", then: ({ handle }) => act(() => handle.show("outside")), laterKeys: " more" },
    { name: "the text it holds from outside", keys: "(typed", then: ({ handle }) => act(() => handle.show("(typed)")), laterKeys: " more" },
    { name: "an update of the editor itself", keys: "a (b", then: ({ editor }) => updateByItself(editor), laterKeys: ") c" },
    { name: "unmounting", keys: "kept as a draft", then: ({ unmount }) => unmount() },
    { name: "nothing, with brackets and backticks", keys: "call `f(a[0])` and {b} or ((c)" },
    { name: "nothing, with a fence", keys: "```py (`a" },
    { name: "nothing, over a wrapped selection", selected: "word", keys: "*(a) b" },
  ])("ends as if typed by hand, followed by $name", async (burst) => {
    const byHand = await typed(burst, HAND_GAP_MS)

    expect(await typed(burst, BURST_GAP_MS)).toEqual(byHand)
  })

  it("reaches the owner at once and the editor in the next frame", async () => {
    const onChange = vi.fn()
    render(<ComposerEditor value="" onChange={onChange} onSubmit={() => {}} />)
    const editor = composerEditor()

    typeKeys(editor, "dictated", BURST_GAP_MS)

    expect(onChange).toHaveBeenLastCalledWith("dictated", 8)
    expect(draftText(editor)).toBe("d")
    await nextFrame()
    expect(draftText(editor)).toBe("dictated")
  })
})
