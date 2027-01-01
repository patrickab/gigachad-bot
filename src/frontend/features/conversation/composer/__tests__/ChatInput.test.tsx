import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { createRef, Profiler } from "react"
import { File as FileIcon } from "lucide-react"
import type { Attachment } from "@/lib/domain/types"
import { uploadFile } from "@/lib/client"
import { composerEditor, draftCaret, draftText, pressKey, sendText, typeBurst, typeInto } from "@/components/ui/__tests__/composerDriver"
import { ChatInput, type ChatContext, type ChatInputHandle, type ComposerMessage, type SendAnswer, type SendOutcome } from "../ChatInput"
import type { CompleteDraft, ComposerCompletion } from "../CompletionMenu"
import { addComment, clearComments } from "@/components/content/passages/commentStore"
import { stageChip } from "../composerChips"
import { composerDraftText, forgetComposerDraft, moveComposerDraft, updateComposerDraft } from "../useComposerDraft"

vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  uploadFile: vi.fn(async (_chatId: string, file: File) => ({ name: file.name, mime: file.type, url: `/uploads/${file.name}` })),
  // Never answers, so whatever waits for a reference read stays undone
  attachReference: vi.fn(() => new Promise<never>(() => {})),
}))
// Most of what this file would import
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
vi.mock("@/lib/canvasExport", () => ({ renderStrokesToJpeg: async () => new Blob(["jpg"], { type: "image/jpeg" }) }))
vi.mock("@/contexts/ProjectContext", () => ({
  useDisplayName: () => (slug: string | null, path: string) => slug === "proj" && path === "project/proj/document/plan.md" ? "Roadmap.md" : undefined,
}))

let mockIsBackendDown = false
vi.mock("@/hooks/useConnectionState", () => ({ useIsBackendDown: () => mockIsBackendDown }))

const notes = (content: string): Attachment => ({ name: "notes.md", mime: "text/markdown", url: "", content, active: true })

const messageOf = (text: string, attachments: unknown[] = []) => expect.objectContaining({ text, attachments })
const sentAttachments = (onSend: Mock) => (onSend.mock.calls[0][0] as ComposerMessage).attachments

function renderComposer(context: ChatContext) {
  return render(<ChatInput chatId="c1" onSend={() => {}} context={context} />)
}

function contextOf(attachments: ChatContext["attachments"]): ChatContext {
  return { attachments, onToggleActive: vi.fn(), onRemove: vi.fn(), onOpen: vi.fn() }
}

describe("ChatInput context chips", () => {
  it("routes open, toggle and remove to the message that carries the attachment", () => {
    const second = notes("v2")
    const context = contextOf([{ messageIndex: 0, attachment: notes("v1") }, { messageIndex: 2, attachment: second }])
    renderComposer(context)

    fireEvent.click(screen.getAllByRole("button", { name: "Preview notes.md" })[1])
    fireEvent.click(screen.getAllByRole("button", { name: "Exclude notes.md from context" })[1])
    fireEvent.click(screen.getAllByRole("button", { name: "Remove notes.md" })[1])

    expect(context.onOpen).toHaveBeenCalledWith(2, second)
    expect(context.onToggleActive).toHaveBeenCalledWith(2, "notes.md")
    expect(context.onRemove).toHaveBeenCalledWith(2, "notes.md")
  })
})

describe("ChatInput keys", () => {
  afterEach(() => { cleanup(); vi.useRealTimers() })

  const fileCompletion = async () => [{ label: "a.ts", icon: FileIcon, from: 0, to: 2, insert: "@a.ts ", caretOffset: 6 }]

  async function renderOpenMenu(onSend = vi.fn()) {
    vi.useFakeTimers()
    render(<ChatInput chatId="c1" onSend={onSend} complete={fileCompletion} />)
    const draft = composerEditor()
    draft.focus()
    typeInto(draft, "@a")
    await act(() => vi.advanceTimersByTimeAsync(100))
    expect(screen.getByRole("listbox")).toBeInTheDocument()
    return draft
  }

  it("inserts a line break on Shift+Enter without sending, Enter sends", () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" onSend={onSend} />)
    const draft = composerEditor()
    typeInto(draft, "first")

    pressKey(draft, "Enter", { shiftKey: true })
    expect(onSend).not.toHaveBeenCalled()
    expect(draftText(draft)).toBe("first\n")

    typeInto(draft, "first\nsecond")
    pressKey(draft, "Enter")
    expect(onSend).toHaveBeenCalledWith(messageOf("first\nsecond"))
    expect(draftText(draft)).toBe("")
  })

  it("lets an open completion menu take Enter: it applies the suggestion, caret after it, and sends nothing", async () => {
    const onSend = vi.fn()
    const draft = await renderOpenMenu(onSend)

    pressKey(draft, "Enter")

    expect(onSend).not.toHaveBeenCalled()
    expect(draftText(draft)).toBe("@a.ts ")
    expect(draftCaret(draft)).toBe("@a.ts ".length)
    expect(screen.queryByRole("option")).toBeNull()
  })

  it("closes an open completion menu on Escape first, then leaves the draft", async () => {
    const draft = await renderOpenMenu()

    pressKey(draft, "Escape")
    expect(screen.queryByRole("listbox")).toBeNull()
    expect(draft).toHaveFocus()

    pressKey(draft, "Escape")
    expect(draft).not.toHaveFocus()
    expect(draftText(draft)).toBe("@a")
  })
})

describe("ChatInput picker", () => {
  const options = ["./scripts/setup.sh", "./README.md", "./notes/readme-old.md"]

  function renderPicker() {
    const onSend = vi.fn()
    const picker = {
      label: "Files changed by this session",
      items: (query: string) => options.filter((option) => option.toLowerCase().includes(query)).map((option) => ({ key: option, label: option })),
      onPick: vi.fn(),
      onCancel: vi.fn(),
    }
    render(<ChatInput chatId="c1" onSend={onSend} picker={picker} />)
    return { onSend, picker, draft: composerEditor() }
  }

  it("takes focus, filters by the draft and picks the arrowed row on Enter without sending it", () => {
    const { onSend, picker, draft } = renderPicker()
    expect(draft).toHaveFocus()
    typeInto(draft, "readme")
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual(["./README.md", "./notes/readme-old.md"])
    pressKey(draft, "ArrowDown")
    pressKey(draft, "Enter")
    expect(picker.onPick).toHaveBeenCalledWith("./notes/readme-old.md")
    expect(onSend).not.toHaveBeenCalled()
    expect(draftText(draft)).toBe("")
  })

  it("keeps the menu open without matches, Enter then neither picks nor sends, Escape cancels", () => {
    const { onSend, picker, draft } = renderPicker()
    typeInto(draft, "zzz")
    expect(screen.getByRole("listbox", { name: "Files changed by this session" })).toHaveTextContent("No matches")
    pressKey(draft, "Enter")
    expect(picker.onPick).not.toHaveBeenCalled()
    expect(onSend).not.toHaveBeenCalled()
    pressKey(draft, "Escape")
    expect(picker.onCancel).toHaveBeenCalledOnce()
    expect(draftText(draft)).toBe("")
  })
})

describe("ChatInput while streaming", () => {
  function renderStreaming(sendWhileStreaming: boolean) {
    const onSend = vi.fn()
    const onCancel = vi.fn()
    render(<ChatInput chatId="c1" onSend={onSend} onCancel={onCancel} isStreaming sendWhileStreaming={sendWhileStreaming} />)
    return { onSend, onCancel, draft: composerEditor() }
  }

  it("blocks sends by default, the button only stops", () => {
    const { onSend, draft } = renderStreaming(false)
    sendText(draft, "more")
    expect(onSend).not.toHaveBeenCalled()
    expect(screen.getByRole("button", { name: "Stop generating" })).toBeInTheDocument()
  })

  it("with sendWhileStreaming, sends a draft by Ctrl+Enter or button and stops with an empty draft", () => {
    const { onSend, onCancel, draft } = renderStreaming(true)
    fireEvent.click(screen.getByRole("button", { name: "Stop generating" }))
    expect(onCancel).toHaveBeenCalledOnce()
    sendText(draft, "steer this")
    expect(onSend).toHaveBeenLastCalledWith(messageOf("steer this"))
    typeInto(draft, "and this")
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))
    expect(onSend).toHaveBeenLastCalledWith(messageOf("and this"))
    expect(screen.getByRole("button", { name: "Stop generating" })).toBeInTheDocument()
  })
})

describe("ChatInput draft", () => {
  it("keeps unsent text of its conversation across closing, and drops it once sent", () => {
    const onSend = vi.fn()
    const first = render(<ChatInput chatId="c1" draftKey="chat:a" onSend={onSend} />)
    typeInto(composerEditor(), "half a thought")
    first.unmount()

    render(<ChatInput chatId="c2" draftKey="chat:b" onSend={onSend} />)
    expect(draftText(composerEditor())).toBe("")
    cleanup()

    render(<ChatInput chatId="c3" draftKey="chat:a" onSend={onSend} />)
    expect(draftText(composerEditor())).toBe("half a thought")
    pressKey(composerEditor(), "Enter", { ctrlKey: true })
    expect(onSend).toHaveBeenCalledWith(messageOf("half a thought"))
    cleanup()

    render(<ChatInput chatId="c4" draftKey="chat:a" onSend={onSend} />)
    expect(draftText(composerEditor())).toBe("")
  })

  it("keeps attached images of its conversation across a reload, and drops them once sent", async () => {
    const onSend = vi.fn()
    const image = new File(["png"], "shot.png", { type: "image/png" })
    const attached = expect.objectContaining({ name: "shot.png", url: "/uploads/shot.png" })
    const ref = createRef<ChatInputHandle>()
    const first = render(<ChatInput ref={ref} chatId="c1" draftKey="files:a" onSend={onSend} />)
    await act(async () => { ref.current?.addFiles([image]) })
    first.unmount()

    const other = render(<ChatInput ref={ref} chatId="c2" draftKey="files:b" onSend={onSend} />)
    expect(ref.current?.attachments()).toEqual([])
    other.unmount()

    const second = render(<ChatInput ref={ref} chatId="c1" draftKey="files:a" onSend={onSend} />)
    expect(ref.current?.attachments()).toEqual([attached])
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))
    expect(onSend).toHaveBeenCalledWith(messageOf("", [attached]))
    second.unmount()

    render(<ChatInput ref={ref} chatId="c1" draftKey="files:a" onSend={onSend} />)
    expect(ref.current?.attachments()).toEqual([])
  })

  it("moves attached files along when the conversation gets another key", async () => {
    const ref = createRef<ChatInputHandle>()
    const composer = (draftKey: string) => <ChatInput ref={ref} chatId="c1" draftKey={draftKey} onSend={() => {}} />
    const { rerender } = render(composer("files:new"))
    await act(async () => { ref.current?.addFiles([new File(["png"], "shot.png", { type: "image/png" })]) })
    act(() => moveComposerDraft("files:new", "files:saved"))
    expect(ref.current?.attachments()).toEqual([])
    rerender(composer("files:saved"))
    expect(ref.current?.attachments()).toHaveLength(1)

    act(() => moveComposerDraft("files:saved", "files:chat", () => []))
    expect(ref.current?.attachments()).toEqual([])
    rerender(composer("files:chat"))
    expect(ref.current?.attachments()).toEqual([])
  })
})

describe("ChatInput chips", () => {
  const lines = (count: number) => Array.from({ length: count }, (_, index) => `line ${index}`).join("\n")
  const paste = (text: string) => fireEvent.paste(composerEditor(), { clipboardData: { files: [], items: [], getData: () => text } })

  it("turns a large paste into a chip and leaves a small one to the draft", () => {
    render(<ChatInput chatId="c1" onSend={() => {}} />)

    paste("short")
    expect(draftText(composerEditor())).toBe("short")
    paste(`${lines(40)}\n`)

    expect(screen.getByText("pasted text · 40 lines")).toBeInTheDocument()
    expect(draftText(composerEditor())).toBe("short")
  })

  it("sends without typed text and appends chip text verbatim in staging order", () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" draftKey="chips:send" onSend={onSend} />)
    const big = lines(31)
    paste(big)
    act(() => { stageChip("chips:send", { label: "diff hunk", text: "@@ -1 +1 @@\n-a\n+b" }) })

    pressKey(composerEditor(), "Enter", { ctrlKey: true })
    expect(onSend).toHaveBeenLastCalledWith(messageOf(`${big}\n\n@@ -1 +1 @@\n-a\n+b`))
    expect(screen.queryByText("diff hunk")).toBeNull()

    act(() => { stageChip("chips:send", { label: "test output", text: "1 failed" }) })
    sendText(composerEditor(), "  why?  ")
    expect(onSend).toHaveBeenLastCalledWith(messageOf("why?\n\n1 failed"))
  })

  it("removes a chip from the message", () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" draftKey="chips:remove" onSend={onSend} />)
    act(() => {
      stageChip("chips:remove", { label: "first", text: "one" })
      stageChip("chips:remove", { label: "second", text: "two" })
    })

    fireEvent.click(screen.getByRole("button", { name: "Remove first" }))
    expect(screen.queryByText("first")).toBeNull()
    pressKey(composerEditor(), "Enter", { ctrlKey: true })
    expect(onSend).toHaveBeenCalledWith(messageOf("two"))
  })

  it("keeps chips per conversation across switching and closing", () => {
    const first = render(<ChatInput chatId="c1" draftKey="chips:a" onSend={() => {}} />)
    act(() => { stageChip("chips:a", { label: "kept", text: "context" }) })
    first.rerender(<ChatInput chatId="c1" draftKey="chips:b" onSend={() => {}} />)
    expect(screen.queryByText("kept")).toBeNull()

    first.rerender(<ChatInput chatId="c1" draftKey="chips:a" onSend={() => {}} />)
    expect(screen.getByText("kept")).toBeInTheDocument()
    cleanup()

    render(<ChatInput chatId="c2" draftKey="chips:a" onSend={() => {}} />)
    expect(screen.getByText("kept")).toBeInTheDocument()
  })
})

describe("ChatInput stored drafts", () => {
  const KEY = "stored:a"
  const STORED = [
    ["gigachad:draft:stored:a", "half a thought"],
    ["gigachad:chips:stored:a", '[{"id":"1","label":"cite this","text":"cited"}]'],
    ["gigachad:attachments:stored:a", '{"attachments":[{"name":"shot.png","mime":"image/png","url":"/uploads/shot.png","active":true}],"unchosen":[]}'],
  ] as const

  function expectStoredDraft() {
    expect(draftText(composerEditor())).toBe("half a thought")
    expect(screen.getByRole("button", { name: "Edit cite this" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Preview shot.png" })).toBeInTheDocument()
  }

  it("reads text, chips and attachments an earlier build stored", () => {
    for (const [key, value] of STORED) localStorage.setItem(key, value)
    render(<ChatInput chatId="c1" draftKey={KEY} onSend={() => {}} />)
    expectStoredDraft()
  })

  it("shows text, chips and attachments another browser tab stores meanwhile", () => {
    render(<ChatInput chatId="c1" draftKey={KEY} onSend={() => {}} />)
    act(() => {
      for (const [key, value] of STORED) {
        localStorage.setItem(key, value)
        window.dispatchEvent(new StorageEvent("storage", { key }))
      }
    })
    expectStoredDraft()
  })
})

describe("ChatInput after a send", () => {
  const KEY = "after:send"
  afterEach(() => { cleanup(); clearComments(KEY) })

  /** What the composer still holds of a draft of typed text, a chip, an attachment and a comment. */
  const heldParts = () => [
    ...(draftText(composerEditor()) === "" ? [] : [draftText(composerEditor())]),
    ...(screen.queryByRole("button", { name: "Edit chip" }) ? ["chip"] : []),
    ...(screen.queryByRole("button", { name: "Preview shot.png" }) ? ["attachment"] : []),
    ...(screen.queryByRole("region", { name: "Comments" }) ? ["comment"] : []),
  ]
  const EVERYTHING = ["look", "chip", "attachment", "comment"]

  function sendDraft(answer: SendAnswer | void) {
    const onSend = vi.fn(() => answer)
    const ref = createRef<ChatInputHandle>()
    render(<ChatInput ref={ref} chatId="c1" draftKey={KEY} onSend={onSend} />)
    act(() => {
      ref.current?.addAttachment({ name: "shot.png", mime: "image/png", url: "/uploads/shot.png", active: true })
      stageChip(KEY, { label: "chip", text: "staged" })
      addComment(KEY, { document: { key: "a", name: "a.md", isReadable: false }, anchor: { quote: "q", before: "", after: "", at: 0, hash: "h" }, text: "quoted", lines: null, note: "shorter" })
    })
    typeInto(composerEditor(), "look")
    expect(heldParts()).toEqual(EVERYTHING)
    pressKey(composerEditor(), "Enter")
    return onSend
  }

  it.each<{ name: string; answer: SendAnswer | void; held: string[] }>([
    { name: "nothing without an answer", answer: undefined, held: [] },
    { name: "nothing of a sent message", answer: { outcome: "sent" }, held: [] },
    { name: "everything of a refused message", answer: { outcome: "refused" }, held: EVERYTHING },
    { name: "the parts the message leaves out", answer: { leavesOut: ["chips", "comments"], outcome: "sent" }, held: ["chip", "comment"] },
  ])("keeps $name", ({ answer, held }) => {
    sendDraft(answer)
    expect(heldParts()).toEqual(held)
  })

  it.each<{ outcome: string; settle: (sending: PromiseWithResolvers<SendOutcome>) => void; held: string[] }>([
    { outcome: "sent", settle: ({ resolve }) => resolve("sent"), held: ["typed meanwhile"] },
    { outcome: "sent without the comments", settle: ({ resolve }) => resolve("sentWithoutComments"), held: ["typed meanwhile", "comment"] },
    { outcome: "refused", settle: ({ resolve }) => resolve("refused"), held: ["look\n\ntyped meanwhile", "chip", "attachment", "comment"] },
    { outcome: "rejected", settle: ({ reject }) => reject(new Error("offline")), held: ["look\n\ntyped meanwhile", "chip", "attachment", "comment"] },
  ])("empties the composer at once and puts back what a send that is $outcome later did not take", async ({ settle, held }) => {
    const sending = Promise.withResolvers<SendOutcome>()
    sendDraft({ outcome: sending.promise })
    expect(heldParts()).toEqual([])
    typeInto(composerEditor(), "typed meanwhile")
    await act(async () => settle(sending))
    expect(heldParts()).toEqual(held)
  })

  it("hands its owner the typed text, the staged texts and the key it was submitted with", () => {
    const onSend = sendDraft({ outcome: "refused" })
    expect(onSend).toHaveBeenLastCalledWith(expect.objectContaining({ typed: "look", textWithoutComments: "look\n\nstaged", text: expect.stringContaining("look\n\nstaged\n\nComments on a.md:"), isFollowUp: false }))
    pressKey(composerEditor(), "Enter", { altKey: true })
    expect(onSend).toHaveBeenLastCalledWith(expect.objectContaining({ typed: "look", isFollowUp: true }))
  })
})

describe("ChatInput pasted image", () => {
  function pasteImage(draft: HTMLElement): File {
    const image = new File(["png"], "shot.png", { type: "image/png" })
    fireEvent.paste(draft, { clipboardData: { files: [image], items: [{ kind: "file", type: "image/png", getAsFile: () => image }], getData: () => "" } })
    return image
  }

  it("attaches a pasted image and sends it, without text in the draft", async () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" onSend={onSend} />)
    const draft = composerEditor()

    const image = await act(async () => pasteImage(draft))

    expect(uploadFile).toHaveBeenCalledWith("c1", image, null)
    expect(screen.getByRole("button", { name: "Preview shot.png" })).toBeInTheDocument()
    expect(draftText(draft)).toBe("")
    pressKey(draft, "Enter", { ctrlKey: true })
    expect(sentAttachments(onSend).map((attachment) => attachment.name)).toEqual(["shot.png"])
  })

  function pasteWithOpenUpload(onSend = vi.fn()) {
    const upload = Promise.withResolvers<Attachment>()
    vi.mocked(uploadFile).mockReturnValueOnce(upload.promise)
    render(<ChatInput chatId="c1" onSend={onSend} />)
    const draft = composerEditor()
    pasteImage(draft)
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
    expect(onSend).toHaveBeenCalledWith(messageOf("look", [uploaded]))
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

describe("ChatInput completions", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => { cleanup(); vi.useRealTimers() })

  // Longer than the completion request's debounce
  const SETTLE_MS = 100
  const COMMANDS = ["compact", "review", "tidy"]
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
    expect(optionLabels()).toEqual(["/compact", "/review", "/tidy"])

    pressKey(draft, "ArrowUp")
    expect(activeOption()).toBe("/tidy")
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

    typeInto(draft, "/ti")
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))
    fireEvent.click(screen.getByRole("option", { name: "/tidy" }))
    await act(() => vi.advanceTimersByTimeAsync(SETTLE_MS))

    expect(draftText(draft)).toBe("/tidy ")
    expect(draftCaret(draft)).toBe("/tidy ".length)
    expect(draft).toHaveFocus()
  })
})

describe("ChatInput drawing", () => {
  // jsdom has no PointerEvent: without it the canvas never sees which button or pointer drew
  beforeEach(() => vi.stubGlobal("PointerEvent", class extends MouseEvent {
    pointerType: string
    constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerType = init.pointerType ?? "" }
  }))
  afterEach(() => { vi.unstubAllGlobals() })

  it("uploads a drawing of a project chat under the chat's project", async () => {
    render(<ChatInput chatId="c1" slug="physics" onSend={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: "Add attachment" }))
    fireEvent.click(screen.getByText("Drawing"))
    await waitFor(() => expect(document.querySelector("svg.w-full")).not.toBeNull())
    const canvas = document.querySelector("svg.w-full") as SVGSVGElement
    canvas.setPointerCapture = () => {}
    fireEvent.pointerDown(canvas, { button: 0, pointerType: "mouse", clientX: 1, clientY: 1 })
    fireEvent.pointerMove(canvas, { pointerType: "mouse", clientX: 5, clientY: 5 })
    fireEvent.pointerUp(canvas, { pointerType: "mouse" })
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: /Confirm/ })) })

    expect(uploadFile).toHaveBeenCalledWith("c1", expect.anything(), "physics")
  })
})

describe("ChatInput attachments of one name", () => {
  const reference: Attachment = { name: "notes.md", mime: "text/markdown", url: "/raw/docs/notes.md", vaultPath: "/docs/notes.md", active: true }
  const stored: Attachment = { name: "notes.md", mime: "text/markdown", url: "/att/notes.md", active: true }

  it.each([
    { order: "reference first", attached: [reference, stored] },
    { order: "upload first", attached: [stored, reference] },
    { order: "reference attached twice", attached: [stored, reference, reference] },
  ])("keeps the upload's stored name, by which the backend finds it, and renames the reference ($order)", async ({ attached }) => {
    const onSend = vi.fn()
    const ref = { current: null as import("../ChatInput").ChatInputHandle | null }
    render(<ChatInput ref={ref} chatId="c1" onSend={onSend} />)
    act(() => attached.forEach((attachment) => ref.current?.addAttachment(attachment)))
    pressKey(composerEditor(), "Enter", { ctrlKey: true })

    const sentNames = Object.fromEntries(sentAttachments(onSend).map(({ url, name }) => [url, name]))
    expect(sentNames).toEqual({ [stored.url]: "notes.md", [reference.url]: "notes (2).md" })
    expect(sentAttachments(onSend)).toHaveLength(2)
  })
})

describe("ChatInput image browsing", () => {
  it("shows the next draft image at once, without reading a referenced one again", () => {
    const uploaded: Attachment = { name: "a.png", mime: "image/png", url: "/att/a.png", active: true }
    const referenced: Attachment = { name: "b.png", mime: "image/png", url: "/raw/docs/b.png", vaultPath: "/docs/b.png", active: true }
    const ref = { current: null as ChatInputHandle | null }
    render(<ChatInput ref={ref} chatId="c1" onSend={() => {}} />)
    act(() => [uploaded, referenced].forEach((attachment) => ref.current?.addAttachment(attachment)))

    fireEvent.click(screen.getByRole("button", { name: "Preview a.png" }))
    fireEvent.keyDown(window, { key: "ArrowRight" })

    expect(screen.getByRole("dialog").querySelector("img")?.getAttribute("src")).toContain(referenced.url)
  })
})

describe("ChatInput PDF extraction choice", () => {
  async function uploadPdf(onSend: () => void) {
    vi.mocked(uploadFile).mockResolvedValueOnce({ name: "paper.pdf", mime: "application/pdf", url: "/paper.pdf", active: true })
    const ref = { current: null as import("../ChatInput").ChatInputHandle | null }
    render(<ChatInput ref={ref} chatId="c1" onSend={onSend} />)
    await act(async () => { ref.current?.addFiles([new File(["%PDF"], "paper.pdf", { type: "application/pdf" })]) })
    return screen.getByRole("group", { name: "Extract the text of paper.pdf with MinerU?" })
  }

  it("Escape sends the PDF without any text extraction", async () => {
    const onSend = vi.fn()
    await uploadPdf(onSend)
    const draft = composerEditor()
    pressKey(draft, "Enter", { ctrlKey: true })
    expect(onSend).not.toHaveBeenCalled()

    fireEvent.keyDown(window, { key: "Escape" })
    pressKey(draft, "Enter", { ctrlKey: true })

    expect(screen.queryByRole("group")).toBeNull()
    const [sent] = sentAttachments(onSend)
    expect(sent.noExtract).toBe(true)
  })

  it("Enter leaves the PDF to MinerU", async () => {
    const onSend = vi.fn()
    const question = await uploadPdf(onSend)

    fireEvent.keyDown(question, { key: "Enter" })
    pressKey(composerEditor(), "Enter", { ctrlKey: true })

    const [sent] = sentAttachments(onSend)
    expect(sent.noExtract).toBeUndefined()
  })
})

describe("ChatInput typed into faster than pictures are drawn", () => {
  const DRAFT_KEY = "pi:burst"
  const TEXT = "every key of this counts"
  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { cleanup(); vi.useRealTimers(); forgetComposerDraft(DRAFT_KEY) })

  it("sends the whole text by an Enter right after the last key and empties the editor", () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" draftKey={DRAFT_KEY} onSend={onSend} />)
    const draft = composerEditor()

    typeBurst(draft, TEXT, () => pressKey(draft, "Enter"))

    expect(onSend).toHaveBeenCalledExactlyOnceWith(messageOf(TEXT))
    expect(draftText(draft)).toBe("")
    expect(composerDraftText(DRAFT_KEY)).toBe("")
  })

  it("keeps the whole text when it unmounts right after the last key", () => {
    const { unmount } = render(<ChatInput chatId="c1" draftKey={DRAFT_KEY} onSend={vi.fn()} />)

    typeBurst(composerEditor(), TEXT, unmount)

    expect(composerDraftText(DRAFT_KEY)).toBe(TEXT)
  })

  it("shows a draft set from elsewhere to the text last drawn", () => {
    render(<ChatInput chatId="c1" draftKey={DRAFT_KEY} onSend={vi.fn()} />)
    const draft = composerEditor()
    typeInto(draft, "drawn")

    typeBurst(draft, " and more")
    act(() => updateComposerDraft(DRAFT_KEY, () => "drawn"))

    expect(draftText(draft)).toBe("drawn")
  })

  it("keeps showing a draft that moves to the composer's next key", () => {
    const movedKey = "pi:burst-moved"
    const composer = (draftKey: string) => <ChatInput chatId="c1" draftKey={draftKey} onSend={vi.fn()} />
    const { rerender } = render(composer(DRAFT_KEY))
    const draft = composerEditor()
    typeInto(draft, TEXT)

    act(() => {
      moveComposerDraft(DRAFT_KEY, movedKey)
      rerender(composer(movedKey))
    })

    expect(draftText(draft)).toBe(TEXT)
    expect(composerDraftText(movedKey)).toBe(TEXT)
    forgetComposerDraft(movedKey)
  })

  it("renders once for all keys of a frame", () => {
    const onRender = vi.fn()
    render(<Profiler id="composer" onRender={onRender}><ChatInput chatId="c1" draftKey={DRAFT_KEY} onSend={vi.fn()} /></Profiler>)
    const draft = composerEditor()
    typeInto(draft, "The first key enables sending. ")
    act(() => vi.runAllTimers())
    onRender.mockClear()

    for (const character of TEXT) typeBurst(draft, character)
    act(() => vi.runAllTimers())

    expect(onRender).toHaveBeenCalledOnce()
  })
})

describe("ChatInput while the backend is unreachable", () => {
  beforeEach(() => { mockIsBackendDown = true; vi.mocked(uploadFile).mockClear() })
  afterEach(() => { mockIsBackendDown = false })

  it("refuses Enter sends and keeps the draft while the backend is down", () => {
    const onSend = vi.fn()
    render(<ChatInput chatId="c1" onSend={onSend} />)
    const draft = composerEditor()
    typeInto(draft, "wait for it")
    expect(screen.getByRole("status").textContent).toContain("Backend unreachable")
    pressKey(draft, "Enter")
    expect(onSend).not.toHaveBeenCalled()
    expect(draftText(draft)).toBe("wait for it")
  })

  it("refuses pasted images and the attach menu while the backend is down", async () => {
    render(<ChatInput chatId="c1" onSend={vi.fn()} />)
    const draft = composerEditor()
    const image = new File(["png"], "shot.png", { type: "image/png" })

    await act(async () => {
      fireEvent.paste(draft, { clipboardData: { files: [image], items: [{ kind: "file", type: "image/png", getAsFile: () => image }], getData: () => "" } })
    })

    expect(uploadFile).not.toHaveBeenCalled()
    expect(screen.queryByRole("button", { name: "Preview shot.png" })).toBeNull()
    expect(screen.getByRole("button", { name: "Add attachment" })).toBeDisabled()
  })
})
