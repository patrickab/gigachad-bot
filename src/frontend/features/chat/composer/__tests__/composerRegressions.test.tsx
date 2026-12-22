// Regression tests of the chat composer's CodeMirror editor against what its textarea did: pasted images attach, and
// `/` and `@` completions pick by keyboard (arrows, Enter, Tab) and by mouse with the caret after the inserted text.
// Large pastes (composerChips.test), drafts across remounts and Enter on a completion (ChatInput.test) are proven there.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { Attachment } from "@/lib/domain/types"
import { uploadFile } from "@/lib/client"
import { composerEditor, draftCaret, draftText, pressKey, typeInto } from "@/components/ui/__tests__/composerDriver"
import { ChatInput } from "../ChatInput"
import type { CompleteDraft, ComposerCompletion } from "../CompletionMenu"

vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  uploadFile: vi.fn(async (_chatId: string, file: File) => ({ name: file.name, mime: file.type, url: `/uploads/${file.name}` })),
}))

/** Longer than the completion request's debounce. */
const SETTLE_MS = 100

const COMMANDS = ["compact", "review", "skill:tidy"]
const FILES = ["src/app.ts", "src/lib.ts", "README.md"]

const completion = (label: string, from: number, to: number, insert: string): ComposerCompletion => ({ label, from, to, insert, caretOffset: insert.length })

/** Like a Pi composer's source: commands for a lone `/word`, else files for the `@` word ending at the caret. */
const completeCommandsAndFiles: CompleteDraft = async (text, caret) => {
  if (/^\/\S*$/.test(text)) {
    const query = text.slice(1)
    return COMMANDS.filter((name) => name.startsWith(query)).map((name) => completion(`/${name}`, 0, text.length, `/${name} `))
  }
  const atWord = /(?:^|\s)@(\S*)$/.exec(text.slice(0, caret))
  if (!atWord) return []
  const from = caret - atWord[1].length - 1
  return FILES.filter((path) => path.includes(atWord[1])).map((path) => completion(path, from, caret, `@${path} `))
}

describe("composer pasted image", () => {
  afterEach(cleanup)

  it("attaches a pasted image and sends it, without text in the draft", async () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" onSend={onSend} />)
    const draft = composerEditor()
    const image = new File(["png"], "shot.png", { type: "image/png" })

    await act(async () => {
      fireEvent.paste(draft, { clipboardData: { files: [image], items: [{ kind: "file", type: "image/png", getAsFile: () => image }], getData: () => "" } })
    })

    expect(uploadFile).toHaveBeenCalledWith("c1", image, null)
    expect(screen.getByRole("button", { name: "Preview shot.png" })).toBeInTheDocument()
    expect(draftText(draft)).toBe("")
    pressKey(draft, "Enter", { ctrlKey: true })
    const [, sentAttachments] = onSend.mock.calls[0] as [string, Attachment[]]
    expect(sentAttachments.map((attachment) => attachment.name)).toEqual(["shot.png"])
  })

  /** Paste an image whose upload stays open until the returned promise parts settle it. */
  function pasteWithOpenUpload(onSend = vi.fn()) {
    const upload = Promise.withResolvers<Attachment>()
    vi.mocked(uploadFile).mockReturnValueOnce(upload.promise)
    render(<ChatInput chatId="c1" onSend={onSend} />)
    const draft = composerEditor()
    const image = new File(["png"], "shot.png", { type: "image/png" })
    fireEvent.paste(draft, { clipboardData: { files: [image], items: [{ kind: "file", type: "image/png", getAsFile: () => image }], getData: () => "" } })
    return { upload, draft, onSend }
  }
  const uploaded: Attachment = { name: "img-01.png", mime: "image/png", url: "/uploads/img-01.png", active: true }

  it("shows the chip while it uploads and holds the send until it arrived", async () => {
    const { upload, draft, onSend } = pasteWithOpenUpload()

    expect(screen.getByRole("button", { name: "Preview shot.png" })).toBeInTheDocument()
    typeInto(draft, "look")
    pressKey(draft, "Enter", { ctrlKey: true })
    expect(onSend).not.toHaveBeenCalled()

    await act(async () => upload.resolve(uploaded))
    pressKey(draft, "Enter", { ctrlKey: true })
    expect(onSend).toHaveBeenCalledWith("look", [uploaded])
  })

  it("peeks at the attachment when the chip's icon is hovered while it uploads", async () => {
    pasteWithOpenUpload()

    fireEvent.mouseOver(screen.getByRole("button", { name: "Preview shot.png" }).firstElementChild!)

    await waitFor(() => expect(document.querySelector('body > [aria-hidden="true"]')).toBeInTheDocument())
  })

  it("drops an upload removed before it finished", async () => {
    const { upload } = pasteWithOpenUpload()

    fireEvent.click(screen.getByRole("button", { name: "Remove shot.png" }))
    await act(async () => upload.resolve(uploaded))

    expect(screen.queryByRole("button", { name: /^Preview/ })).toBeNull()
  })

  it("names a failed upload", async () => {
    const { upload } = pasteWithOpenUpload()

    await act(async () => upload.reject(new Error("offline")))

    expect(screen.getByRole("alert")).toHaveTextContent("Could not upload shot.png")
    expect(screen.queryByRole("button", { name: /^Preview/ })).toBeNull()
  })
})

describe("composer completions", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { cleanup(); vi.useRealTimers() })

  /** A focused composer completing Pi's commands and files, with `text` typed and the caret at `caret`. */
  async function renderTyped(text: string, caret = text.length) {
    render(<ChatInput chatId="c1" onSend={vi.fn()} complete={completeCommandsAndFiles} />)
    const draft = composerEditor()
    draft.focus()
    typeInto(draft, text, caret)
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))
    return draft
  }

  const optionLabels = () => screen.getAllByRole("option").map((option) => option.textContent)
  const activeOption = () => screen.getByRole("option", { selected: true }).textContent

  it("moves through / commands with the arrows, wrapping, and Tab inserts the active one", async () => {
    const draft = await renderTyped("/")
    expect(optionLabels()).toEqual(["/compact", "/review", "/skill:tidy"])

    pressKey(draft, "ArrowUp")
    expect(activeOption()).toBe("/skill:tidy")
    pressKey(draft, "ArrowDown")
    pressKey(draft, "ArrowDown")
    expect(activeOption()).toBe("/review")
    pressKey(draft, "Tab")
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))

    expect(draftText(draft)).toBe("/review ")
    expect(draftCaret(draft)).toBe("/review ".length)
    expect(screen.queryByRole("listbox")).toBeNull()
    expect(draft).toHaveFocus()
  })

  it("picks an arrowed @ file with Enter in the middle of the draft, caret right after it", async () => {
    const draft = await renderTyped("see @ please", "see @".length)
    pressKey(draft, "ArrowDown")
    pressKey(draft, "Enter")
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))

    expect(draftText(draft)).toBe("see @src/lib.ts  please")
    expect(draftCaret(draft)).toBe("see @src/lib.ts ".length)
    expect(screen.queryByRole("listbox")).toBeNull()
  })

  it("picks a clicked @ file and a clicked / command, focus kept in the draft and caret after the insertion", async () => {
    const draft = await renderTyped("see @ please", "see @".length)
    const file = screen.getByRole("option", { name: "README.md" })
    // The menu keeps focus in the draft on press: its blur would close the menu before the click lands
    expect(fireEvent.mouseDown(file)).toBe(false)
    fireEvent.click(file)
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))

    expect(draftText(draft)).toBe("see @README.md  please")
    expect(draftCaret(draft)).toBe("see @README.md ".length)
    expect(draft).toHaveFocus()

    typeInto(draft, "/sk")
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))
    fireEvent.click(screen.getByRole("option", { name: "/skill:tidy" }))
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))

    expect(draftText(draft)).toBe("/skill:tidy ")
    expect(draftCaret(draft)).toBe("/skill:tidy ".length)
    expect(draft).toHaveFocus()
  })
})
