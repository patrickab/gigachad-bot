// Tests of the chat composer: keys (line breaks, sends, menus first), pickers, streaming sends, drafts, drawings, PDF extraction.
// The draft is driven through `composerDriver`, since the composer's editor is CodeMirror, not a textarea.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { File as FileIcon } from "lucide-react"
import type { Attachment } from "@/lib/domain/types"
import { uploadFile } from "@/lib/client"
import { composerEditor, draftCaret, draftText, pressKey, sendText, typeInto } from "@/components/ui/__tests__/composerDriver"
import { ChatInput, type ChatContext } from "../ChatInput"

vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  uploadFile: vi.fn(async () => ({ name: "drawing.jpg", mime: "image/jpeg", url: "/drawing.jpg" })),
}))
vi.mock("@/lib/canvasExport", () => ({ renderStrokesToJpeg: async () => new Blob(["jpg"], { type: "image/jpeg" }) }))
vi.mock("@/contexts/ProjectContext", () => ({
  useDisplayName: () => (slug: string | null, path: string) => slug === "proj" && path === "project/proj/document/plan.md" ? "Roadmap.md" : undefined,
}))

/** What `useIsBackendDown` reports to the composer. */
let mockIsBackendDown = false
vi.mock("@/hooks/useConnectionState", () => ({ useIsBackendDown: () => mockIsBackendDown }))

const notes = (content: string): Attachment => ({ name: "notes.md", mime: "text/markdown", url: "", content, active: true })

function renderComposer(context: ChatContext) {
  return render(<ChatInput chatId="c1" onSend={() => {}} context={context} />)
}

function contextOf(attachments: ChatContext["attachments"]): ChatContext {
  return { attachments, onToggleActive: vi.fn(), onRemove: vi.fn(), onOpen: vi.fn() }
}

describe("ChatInput context chips", () => {
  afterEach(cleanup)

  it("routes open, toggle and remove to the message that carries the attachment", () => {
    // The same file name attached to two messages: each chip acts on its own message.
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

  /** A composer whose draft `@a` shows the completion menu. */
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
    expect(onSend).toHaveBeenCalledWith("first\nsecond", [])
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
  afterEach(cleanup)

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
  afterEach(cleanup)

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
    expect(onSend).toHaveBeenLastCalledWith("steer this", [])
    typeInto(draft, "and this")
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))
    expect(onSend).toHaveBeenLastCalledWith("and this", [])
    expect(screen.getByRole("button", { name: "Stop generating" })).toBeInTheDocument()
  })
})

describe("ChatInput draft", () => {
  beforeEach(() => {
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
  })
  afterEach(() => { cleanup(); vi.unstubAllGlobals() })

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
    expect(onSend).toHaveBeenCalledWith("half a thought", [])
    cleanup()

    render(<ChatInput chatId="c4" draftKey="chat:a" onSend={onSend} />)
    expect(draftText(composerEditor())).toBe("")
  })
})

describe("ChatInput drawing", () => {
  // jsdom has no PointerEvent: without it the canvas never sees which button or pointer drew
  beforeEach(() => vi.stubGlobal("PointerEvent", class extends MouseEvent {
    pointerType: string
    constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerType = init.pointerType ?? "" }
  }))
  afterEach(() => { cleanup(); vi.unstubAllGlobals() })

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
  afterEach(cleanup)

  const reference: Attachment = { name: "notes.md", mime: "text/markdown", url: "/raw/docs/notes.md", vaultPath: "/docs/notes.md", active: true }
  const stored: Attachment = { name: "notes.md", mime: "text/markdown", url: "/att/notes.md", active: true }

  it.each([
    { order: "reference first", attached: [reference, stored] },
    { order: "upload first", attached: [stored, reference] },
    { order: "reference attached twice", attached: [stored, reference, reference] },
  ])("keeps the upload's stored name, by which the backend finds it, and renames the reference ($order)", async ({ attached }) => {
    const onSend = vi.fn<(text: string, attachments: Attachment[]) => void>()
    const ref = { current: null as import("../ChatInput").ChatInputHandle | null }
    render(<ChatInput ref={ref} chatId="c1" onSend={onSend} />)
    act(() => attached.forEach((attachment) => ref.current?.addAttachment(attachment)))
    pressKey(composerEditor(), "Enter", { ctrlKey: true })

    const sentNames = Object.fromEntries(onSend.mock.calls[0][1].map(({ url, name }) => [url, name]))
    expect(sentNames).toEqual({ [stored.url]: "notes.md", [reference.url]: "notes (2).md" })
    expect(onSend.mock.calls[0][1]).toHaveLength(2)
  })
})

describe("ChatInput PDF extraction choice", () => {
  afterEach(cleanup)

  async function uploadPdf(onSend: (text: string, attachments: Attachment[]) => void) {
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
    const [sent] = onSend.mock.calls[0][1] as Attachment[]
    expect(sent.noExtract).toBe(true)
  })

  it("Enter leaves the PDF to MinerU", async () => {
    const onSend = vi.fn()
    const question = await uploadPdf(onSend)

    fireEvent.keyDown(question, { key: "Enter" })
    pressKey(composerEditor(), "Enter", { ctrlKey: true })

    const [sent] = onSend.mock.calls[0][1] as Attachment[]
    expect(sent.noExtract).toBeUndefined()
  })
})

describe("ChatInput while the backend is unreachable", () => {
  beforeEach(() => { mockIsBackendDown = true; vi.mocked(uploadFile).mockClear() })
  afterEach(() => { cleanup(); mockIsBackendDown = false })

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
