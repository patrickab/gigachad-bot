// Tests an agent thread's view over a faked thread: its transcript, what is sent, held or taken back, and its timings.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useState } from "react"
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react"
import { composerEditor, draftText, pressKey, sendText as sendComposerText, typeInto } from "@/components/ui/__tests__/composerDriver"
import {
  ApiError, deleteAttachment, fetchThreadCommands, fetchThreadSecrets, keepLocalFile, resetResources, sendPageRecords, uploadFile,
  type Harness, type LiveNotice, type PendingMessage, type TakenBackMessage, type ThreadItem, type Transcript,
} from "@/lib/client"
import { addComment } from "@/components/content/passages/commentStore"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import type { PiInsertion } from "../PiComposer"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { cancelInteraction, startInteraction, startPageRecording } from "@/lib/perf"
import { owedLeads } from "@/lib/workbenchLead"
import { fixedHarness, threadModelControls, ThreadView } from "../ThreadView"
import { useThreadTurnActions } from "../useThreadTurnActions"

vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => () => {} }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchPiFiles: vi.fn(async () => []),
  fetchThreadCommands: vi.fn(async () => []),
  fetchThreadSecrets: vi.fn(async () => []),
  sendToThread: vi.fn((_threadId: string, ...[text, images, mode]: Parameters<typeof fake.send>) => fake.send(text, images, mode)),
  uploadFile: vi.fn(),
  deleteAttachment: vi.fn(async () => {}),
  sendPageRecords: vi.fn(async () => {}),
}))
vi.mock("@/lib/client/state/liveThread", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/state/liveThread")>(),
  liveThread: () => ({
    store: {
      get: () => ({ isLoaded: true, revision: 1, thread: { transcript: { items: [], status: fake.status } } }),
      subscribe: () => () => {},
    },
    attach: () => () => {},
  }),
}))
vi.mock("@/features/threads/threadLists", () => ({ useHarnesses: () => [] }))
vi.mock("@/lib/client/streams/threadSocket", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/streams/threadSocket")>(),
  observeThreadSocket: (observer: { onSecretsChanged?: (threadId: string) => void }) => {
    fake.announceSecretsChanged = (threadId) => observer.onSecretsChanged?.(threadId)
    return () => {}
  },
}))

const fake = vi.hoisted(() => ({
  items: [] as unknown[],
  streaming: null as unknown,
  earlier: null as { before: string } | null,
  isLoaded: true,
  statusLines: {} as Record<string, string>,
  pending: [] as unknown[],
  notices: [] as unknown[],
  status: "idle" as "idle" | "running",
  interrupt: vi.fn(async () => ({ returned: [] as unknown[], error: null })),
  send: vi.fn<(text: string, images: unknown[], mode: string) => Promise<void>>(async () => {}),
  command: vi.fn(async () => {}),
  announceSecretsChanged: (() => {}) as (threadId: string) => void,
}))
vi.mock("@/features/threads/useThread", () => {
  const actions = { interrupt: fake.interrupt, setModel: async () => {}, command: fake.command, removeTurn: async () => [] }
  const capabilities = new Set(["checkpoints"])
  const transcript = (): Transcript => ({ items: fake.items as ThreadItem[], streaming: fake.streaming as ThreadItem | null, status: fake.status, dialog: null })
  const state = () => ({
    summary: null,
    thread: { transcript: transcript(), contextUsage: null, statusLines: fake.statusLines, pending: fake.pending, earlier: fake.earlier },
    isLoaded: fake.isLoaded, revision: 0, connection: "open", error: null, notices: fake.notices,
  })
  return {
    useThreadSelector: (_threadId: string, select: (current: ReturnType<typeof state>) => unknown) => select(state()),
    useThreadActions: () => actions,
    useThreadCapabilities: () => capabilities,
    useWholeTranscript: () => false,
  }
})

const PDF_LEAD = "Text: /work/pdf/.text/paper.txt"

function sendText(text: string) {
  sendComposerText(composerEditor(), text)
}

describe("ThreadView", () => {
  beforeEach(() => {
    fake.items = []
    fake.streaming = null
    fake.earlier = null
    fake.isLoaded = true
    fake.statusLines = {}
    fake.pending = []
    fake.notices = []
    fake.status = "idle"
  })
  afterEach(() => {
    vi.clearAllMocks()
    vi.unstubAllGlobals()
    resetResources()
  })

  it("renders the thread's items as message and tool rows", () => {
    fake.items = [
      { kind: "user", itemId: "u1", text: "Summarize the paper", images: [], contextLabels: [] },
      { kind: "toolCall", itemId: "c1", callId: "c1", toolName: "read", args: { path: "paper.txt" }, result: { content: "text", isError: false, images: [] } },
      { kind: "assistant", itemId: "a1", text: "The paper studies frogs." },
    ]
    render(<ThreadView threadId="t1" cwd="/work/pdf" />)

    expect(screen.getAllByText("Summarize the paper").length).toBeGreaterThan(0)
    expect(screen.getByText("The paper studies frogs.")).toBeTruthy()
    expect(screen.getByText(/paper\.txt/)).toBeTruthy()
  })

  it("shows why the secret requests could not be read, until a later read succeeds", async () => {
    vi.mocked(fetchThreadSecrets).mockRejectedValueOnce(new Error("Secret store is down"))
    render(<ThreadView threadId="t1" cwd="/work" />)
    expect(await screen.findByText("Secret store is down")).toBeTruthy()

    act(() => fake.announceSecretsChanged("t1"))

    await waitFor(() => expect(screen.queryByText("Secret store is down")).toBeNull())
  })

  it("runs a command and /btw without the waiting comments, which go out with the next message", async () => {
    vi.mocked(fetchThreadCommands).mockResolvedValue([{ name: "factory-defaults", description: "", source: "extension" }])
    const onSideQuestion = vi.fn(async () => {})
    render(<ThreadView threadId="t-comments" cwd="/work" onSideQuestion={onSideQuestion} />)
    act(() => {
      addComment("pi:t-comments", { document: { key: "a", name: "a.md", isReadable: false }, anchor: { quote: "q", before: "", after: "", at: 0, hash: "h" }, text: "quoted", lines: null, note: "shorter" })
    })
    const expectWaiting = () => waitFor(() => expect(screen.getByRole("region", { name: "Comments" })).toHaveTextContent("1 comment"))

    sendText("/factory-defaults")
    await waitFor(() => expect(fake.command).toHaveBeenCalledExactlyOnceWith("factory-defaults", ""))
    await expectWaiting()
    sendText("/btw why")
    await waitFor(() => expect(onSideQuestion).toHaveBeenCalledExactlyOnceWith("/btw why", []))
    await expectWaiting()
    expect(fake.send).not.toHaveBeenCalled()
    sendText("go on")
    await waitFor(() => expect(fake.send).toHaveBeenCalledOnce())
    expect(fake.send.mock.calls[0]![0]).toContain("shorter")
    expect(screen.queryByRole("region", { name: "Comments" })).toBeNull()
    vi.mocked(fetchThreadCommands).mockResolvedValue([])
  })

  it("leads the first send with `lead` only", async () => {
    const onLeadSent = vi.fn()
    render(<ThreadView threadId="t1" cwd="/work/pdf" lead={PDF_LEAD} onLeadSent={onLeadSent} />)

    sendText("summarize the paper")
    await waitFor(() => expect(fake.send).toHaveBeenCalledWith(`${PDF_LEAD}\n\nsummarize the paper`, [], "prompt"))
    expect(onLeadSent).toHaveBeenCalledOnce()

    // The owner has not cleared `lead` yet: the next send still goes without it
    sendText("and the method?")
    await waitFor(() => expect(fake.send).toHaveBeenLastCalledWith("and the method?", [], "prompt"))
    expect(onLeadSent).toHaveBeenCalledOnce()
  })

  it("leads the next send with what a document attached to the thread owes", async () => {
    const onSent = vi.fn(() => owedLeads.set([]))
    owedLeads.set([{ threadId: "t2", lead: "File: other.md", onSent: () => {} }, { threadId: "t1", lead: "File: talk.tex", onSent }])
    render(<ThreadView threadId="t1" cwd="/work/pdf" />)

    sendText("shorten slide 3")
    await waitFor(() => expect(fake.send).toHaveBeenCalledWith("File: talk.tex\n\nshorten slide 3", [], "prompt"))
    expect(onSent).toHaveBeenCalledOnce()
    sendText("and slide 4")
    await waitFor(() => expect(fake.send).toHaveBeenLastCalledWith("and slide 4", [], "prompt"))
  })

  describe("a /command with an image", () => {
    const COMMANDS = [
      { name: "review", description: "", source: "prompt" as const },
      { name: "skill:frogs", description: "", source: "skill" as const },
      { name: "deploy", description: "", source: "extension" as const },
    ]
    const SENT_IMAGE = { mimeType: "image/png", data: btoa("frog") }

    function withImage(): PiInsertion {
      const attachment = { name: "img-01.png", mime: "image/png", url: "/api/files/chat/c1/att/img-01.png", active: true }
      keepLocalFile(attachment.url, new File(["frog"], attachment.name, { type: attachment.mime }))
      return { id: 1, text: "", attachments: [attachment] }
    }

    async function sendWithImage(text: string) {
      await screen.findByRole("button", { name: "Preview img-01.png" })
      sendText(text)
    }

    async function expectKept(text: string) {
      await waitFor(() => expect(draftText(composerEditor())).toBe(text))
      expect(screen.getByRole("button", { name: "Preview img-01.png" })).toBeTruthy()
      expect(fake.send).not.toHaveBeenCalled()
      expect(fake.command).not.toHaveBeenCalled()
    }

    it.each([
      { source: "prompt", text: "/review the sketch", sent: "/review the sketch" },
      { source: "skill", text: "$frogs name it", sent: "/skill:frogs name it" },
      { source: "skill", text: "$frogs\n\nD1 Ship it? → O1 Yes", sent: "/skill:frogs\n\nD1 Ship it? → O1 Yes" },
    ])("is sent with its image when it is a $source command", async ({ text, sent }) => {
      vi.mocked(fetchThreadCommands).mockResolvedValueOnce(COMMANDS)
      render(<ThreadView threadId="t1" cwd="/work/pdf" lead={PDF_LEAD} insertion={withImage()} />)

      await sendWithImage(text)

      await waitFor(() => expect(fake.send).toHaveBeenCalledWith(sent, [SENT_IMAGE], "prompt"))
      expect(fake.command).not.toHaveBeenCalled()
    })

    it("is refused and kept when it is an extension command", async () => {
      vi.mocked(fetchThreadCommands).mockResolvedValueOnce(COMMANDS)
      render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={withImage()} />)

      await sendWithImage("/deploy now")

      expect(await screen.findByText("/deploy takes no images")).toBeTruthy()
      await expectKept("/deploy now")
    })

    it("is kept with the error while the command list cannot be read, and decided once it can", async () => {
      vi.mocked(fetchThreadCommands).mockRejectedValueOnce(new Error("offline")).mockRejectedValueOnce(new Error("No command list"))
      render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={withImage()} />)

      await sendWithImage("/deploy now")
      expect(await screen.findByText("No command list")).toBeTruthy()
      await expectKept("/deploy now")

      vi.mocked(fetchThreadCommands).mockResolvedValueOnce(COMMANDS)
      sendText("/deploy now")
      expect(await screen.findByText("/deploy takes no images")).toBeTruthy()
      await expectKept("/deploy now")
    })

    it("hands a /btw question's image to the side question", async () => {
      const onSideQuestion = vi.fn(async () => {})
      render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={withImage()} onSideQuestion={onSideQuestion} />)

      await sendWithImage("/btw what is this")

      await waitFor(() => expect(onSideQuestion).toHaveBeenCalledWith("/btw what is this", [SENT_IMAGE]))
    })

    it("is kept with the error when its /btw question was not delivered", async () => {
      const onSideQuestion = vi.fn(async () => { throw new Error("Could not fork") })
      render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={withImage()} onSideQuestion={onSideQuestion} />)

      await sendWithImage("/btw what is this")

      expect(await screen.findByText("Could not fork")).toBeTruthy()
      await expectKept("/btw what is this")
    })
  })

  describe("the thread's commands", () => {
    const DEPLOY = { name: "deploy", description: "", source: "extension" as const }

    it("are not requested by showing the thread, and requested once by typing", () => {
      render(<ThreadView threadId="t1" cwd="/work/pdf" />)
      expect(fetchThreadCommands).not.toHaveBeenCalled()

      typeInto(composerEditor(), "h")
      typeInto(composerEditor(), "hi")

      expect(fetchThreadCommands).toHaveBeenCalledExactlyOnceWith("t1")
    })

    it("are waited for by a sent /text nobody typed, which then runs as the command it names", async () => {
      const list = Promise.withResolvers<(typeof DEPLOY)[]>()
      vi.mocked(fetchThreadCommands).mockReturnValueOnce(list.promise)
      render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={{ id: 1, text: "/deploy now" }} />)
      await waitFor(() => expect(draftText(composerEditor())).toBe("/deploy now"))

      pressKey(composerEditor(), "Enter")
      expect(fake.send).not.toHaveBeenCalled()
      list.resolve([DEPLOY])

      await waitFor(() => expect(fake.command).toHaveBeenCalledWith("deploy", "now"))
      expect(fake.send).not.toHaveBeenCalled()
    })

    it("that cannot be read leave a sent /text a message", async () => {
      vi.mocked(fetchThreadCommands).mockRejectedValueOnce(new Error("offline"))
      render(<ThreadView threadId="t1" cwd="/work/pdf" />)

      sendText("/deploy now")

      await waitFor(() => expect(fake.send).toHaveBeenCalledWith("/deploy now", [], "prompt"))
    })
  })

  describe("a rejected turn action", () => {
    const settledTurn = (): ThreadItem[] => [
      { kind: "user", itemId: "u1", text: "Summarize the paper", images: [], contextLabels: [] },
      { kind: "assistant", itemId: "a1", text: "The paper studies frogs." },
    ] as ThreadItem[]

    function editPrompt(text: string) {
      const header = screen.queryByRole("button", { name: "Summarize the paper" })
      if (header) fireEvent.click(header)
      const actions = screen.getByRole("group", { name: "Question actions" })
      fireEvent.click(within(actions).getByRole("button", { name: "Edit message" }))
      const editor = screen.getByRole("textbox", { name: "Edit question" })
      fireEvent.change(editor, { target: { value: text } })
      fireEvent.keyDown(editor, { key: "Enter" })
    }

    it("shows a failed edit and refills an empty draft with its text", async () => {
      fake.items = settledTurn()
      const onEdit = vi.fn(async () => { throw new Error("Wait for the run to finish") })
      render(<ThreadView threadId="t1" cwd="/work/pdf" turnActions={{ onEdit }} />)

      editPrompt("Summarize it briefly")

      expect(await screen.findByText("Wait for the run to finish")).toBeTruthy()
      await waitFor(() => expect(draftText(composerEditor())).toBe("Summarize it briefly"))
    })

    it("refills the draft of a failed edit with the skill's call, not its text", async () => {
      const block = '<skill name="review" location="/lib/review/SKILL.md">\nRead it.\n</skill>'
      const [question, answer] = settledTurn()
      fake.items = [{ ...question, text: `${block}\n\nSummarize the paper` } as ThreadItem, answer]
      const onEdit = vi.fn(async () => { throw new Error("Wait for the run to finish") })
      render(<ThreadView threadId="t1" cwd="/work/pdf" turnActions={{ onEdit }} />)

      editPrompt("Summarize it briefly")

      await waitFor(() => expect(draftText(composerEditor())).toBe("$review Summarize it briefly"))
      expect(onEdit).toHaveBeenCalledWith(expect.anything(), `${block}\n\nSummarize it briefly`)
    })

    it("keeps a draft typed meanwhile when an edit fails", async () => {
      fake.items = settledTurn()
      const onEdit = vi.fn(async () => { throw new Error("Wait for the run to finish") })
      render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={{ id: 1, text: "my draft" }} turnActions={{ onEdit }} />)
      await waitFor(() => expect(draftText(composerEditor())).toBe("my draft"))

      editPrompt("Summarize it briefly")

      expect(await screen.findByText("Wait for the run to finish")).toBeTruthy()
      expect(draftText(composerEditor())).toBe("my draft")
    })

    it("puts a refused edit's text and image behind the draft once its turn is removed", async () => {
      const [question, answer] = settledTurn()
      const image = { id: "img-1", mimeType: "image/png", url: "/api/threads/t-edit/images/img-1" }
      fake.items = [{ ...question, turnId: "turn-1", images: [image] } as ThreadItem, answer]
      fake.send.mockRejectedValueOnce(new ApiError("The model takes no images", 400, "invalid"))
      vi.stubGlobal("fetch", vi.fn(async () => new Response("frog", { headers: { "Content-Type": "image/png" } })))
      vi.mocked(uploadFile).mockImplementation(async (_chatId, file) => (
        { name: file.name, mime: file.type, url: `/api/files/chat/back/att/${file.name}`, active: true }
      ))
      function EditingThreadView() {
        const turnActions = useThreadTurnActions("t-edit")
        return <ThreadView threadId="t-edit" cwd="/work/pdf" turnActions={turnActions} />
      }
      render(<EditingThreadView />)
      typeInto(composerEditor(), "my draft")

      editPrompt("Summarize it briefly")

      expect(await screen.findByRole("button", { name: "Preview image-1.png" })).toBeTruthy()
      expect(draftText(composerEditor())).toBe("my draft\n\nSummarize it briefly")
    })

    it("shows a failed way back and leaves the draft empty", async () => {
      const laterPrompt: ThreadItem = { kind: "user", itemId: "u2", turnId: "turn-2", text: "And the toads?", images: [], contextLabels: [] }
      fake.items = [...settledTurn(), laterPrompt]
      const onRemoveFrom = vi.fn(async () => { throw new Error("Could not go back") })
      render(<ThreadView threadId="t1" cwd="/work/pdf" turnActions={{ onRemoveFrom }} />)

      const header = screen.queryByRole("button", { name: "Summarize the paper" })
      if (header) fireEvent.click(header)
      fireEvent.click(screen.getByRole("button", { name: "Go back to this point" }))
      fireEvent.click(screen.getByRole("button", { name: "Remove" }))

      expect(await screen.findByText("Could not go back")).toBeTruthy()
      expect(draftText(composerEditor())).toBe("")
    })
  })

  describe("the thread's live state in the composer", () => {
    it("shows status lines, the agent-proc line as the inline running control", () => {
      fake.statusLines = { "agent-proc": "2 running", build: "compiling" }
      render(<ThreadView threadId="t1" cwd="/work/pdf" />)

      expect(screen.getByRole("button", { name: "2 running" })).toBeTruthy()
      expect(screen.getByText("compiling")).toBeTruthy()
    })

    it("shows waiting steers apart from follow-ups, those the browser holds first", async () => {
      fake.pending = [
        { id: "p1", delivery: "queue", text: "then write tests", at: "2025-01-01T00:00:00Z" },
        { id: "p2", delivery: "steer", text: "use vitest", at: "2025-01-01T00:00:01Z" },
      ] satisfies PendingMessage[]
      fake.status = "running"
      fake.send.mockRejectedValueOnce(new ApiError("The engine must be updated first", 503, "engine_outdated"))
      const { result } = renderHook(() => useThreadFollowUps("waiting-order"))
      await act(() => result.current.send("held follow-up", [], "followUp"))
      render(<ThreadView threadId="waiting-order" cwd="/work/pdf" />)

      const textsIn = (name: string) => within(screen.getByRole("region", { name })).getAllByRole("listitem").map((row) => row.textContent)
      expect(textsIn("Steering")).toEqual(["use vitest"])
      expect(textsIn("Follow-ups")).toEqual(["held follow-up", "then write tests"])
    })

    it("holds a message the outdated engine refused, and takes it back into the draft", async () => {
      const outdated = new ApiError("The engine must be updated first", 503, "engine_outdated")
      const { promise: repeatAnswer, reject: refuseRepeat } = Promise.withResolvers<void>()
      fake.send
        .mockRejectedValueOnce(outdated)
        .mockReturnValueOnce(repeatAnswer)
      render(<ThreadView threadId="held-text" cwd="/work/pdf" />)

      sendText("go on")
      await waitFor(() => expect(fake.send).toHaveBeenCalledTimes(2))
      act(() => refuseRepeat(outdated))
      fireEvent.click(await screen.findByRole("button", { name: "Take back" }))
      await waitFor(() => expect(draftText(composerEditor())).toBe("go on"))
    })

    describe("the upload of a sent image", () => {
      function renderWithUpload(threadId: string) {
        const url = "https://host/api/assets/attachment/chat/pi%3Anew%3A-w-repo/img-01.png"
        const upload = { name: "img-01 (2).png", mime: "image/png", url, active: true }
        keepLocalFile(url, new File(["frog"], upload.name, { type: upload.mime }))
        render(<ThreadView threadId={threadId} cwd="/work/pdf" insertion={{ id: 1, text: "", attachments: [upload] }} />)
        return screen.findByRole("button", { name: "Preview img-01 (2).png" })
      }

      it("is deleted once its message arrived, not while that is held", async () => {
        const { promise: repeatAnswer, resolve: acceptRepeat } = Promise.withResolvers<void>()
        fake.send.mockRejectedValueOnce(new ApiError("The engine must be updated first", 503, "engine_outdated")).mockReturnValueOnce(repeatAnswer)
        await renderWithUpload("held-upload")

        sendText("see screenshot")
        await waitFor(() => expect(fake.send).toHaveBeenCalledTimes(2))
        expect(deleteAttachment).not.toHaveBeenCalled()

        await act(async () => acceptRepeat())
        expect(deleteAttachment).toHaveBeenCalledExactlyOnceWith("pi:new:-w-repo", "img-01.png", null)
      })

      it("stays when its message is refused", async () => {
        fake.send.mockRejectedValueOnce(new ApiError("The model takes no images", 400, "invalid"))
        await renderWithUpload("refused-upload")

        sendText("see screenshot")
        await screen.findByText("The model takes no images")
        await waitFor(() => expect(draftText(composerEditor())).toBe("see screenshot"))
        expect(screen.getByRole("button", { name: "Preview img-01 (2).png" })).toBeTruthy()
        expect(deleteAttachment).not.toHaveBeenCalled()
      })
    })

    describe("a screenshot message the outdated engine refused", () => {
      const outdated = new ApiError("The engine must be updated first", 503, "engine_outdated")
      const screenshot = { name: "shot.png", mime: "image/png", url: "/api/files/chat/c1/att/shot.png", active: true }

      function HoldingThreadView({ threadId }: { threadId: string }) {
        const [insertion, setInsertion] = useState<PiInsertion | null>({ id: 1, text: "", attachments: [screenshot] })
        return <ThreadView threadId={threadId} cwd="/work/pdf" insertion={insertion} onInserted={() => setInsertion(null)} />
      }

      async function sendRefused(threadId: string) {
        keepLocalFile(screenshot.url, new File(["frog"], screenshot.name, { type: screenshot.mime }))
        fake.send.mockRejectedValueOnce(outdated).mockRejectedValueOnce(outdated)
        vi.mocked(uploadFile).mockImplementation(async (_chatId, file) => (
          { name: file.name, mime: file.type, url: `/api/files/chat/back/att/${file.name}`, active: true }
        ))
        render(<HoldingThreadView threadId={threadId} />)
        await screen.findByRole("button", { name: "Preview shot.png" })
        sendText("see screenshot")
        await screen.findByRole("region", { name: "Follow-ups" })
        expect(screen.queryByRole("button", { name: /^Preview/ })).toBeNull()
      }

      const uploadedSizes = () => vi.mocked(uploadFile).mock.calls.map(([, file]) => file.size)

      it("is back in the composer with text and image after Take back", async () => {
        await sendRefused("held-take-back")

        fireEvent.click(await screen.findByRole("button", { name: "Take back" }))

        expect(await screen.findByRole("button", { name: "Preview image-1.png" })).toBeTruthy()
        expect(draftText(composerEditor())).toBe("see screenshot")
        expect(uploadedSizes()).toEqual(["frog".length])
      })

      it("is back after Stop, with what the engine returned and what was typed meanwhile", async () => {
        fake.status = "running"
        const returned: TakenBackMessage[] = [{ text: "from the engine", images: [{ mimeType: "image/png", data: btoa("tadpole") }] }]
        fake.interrupt.mockResolvedValueOnce({ returned, error: null })
        await sendRefused("held-stop")
        typeInto(composerEditor(), "typed meanwhile")

        fireEvent.keyDown(composerEditor(), { key: "Escape" })

        expect(await screen.findByRole("button", { name: "Preview image-2.png" })).toBeTruthy()
        expect(screen.getByRole("button", { name: "Preview image-1.png" })).toBeTruthy()
        expect(draftText(composerEditor())).toBe("typed meanwhile\n\nfrom the engine\n\nsee screenshot")
        expect(uploadedSizes()).toEqual(["tadpole".length, "frog".length])
      })
    })

    it("shows live notices, a command action running the harness command", async () => {
      fake.notices = [
        { id: "n1", level: "warning", text: "Context almost full", action: { label: "Compact", kind: "command", name: "compact", args: "keep code" } },
        { id: "n2", level: "info", text: "Docs updated", action: { label: "Open", kind: "url", url: "https://example.com/docs" } },
      ] satisfies LiveNotice[]
      const open = vi.fn()
      vi.stubGlobal("open", open)
      render(<ThreadView threadId="t1" cwd="/work/pdf" />)

      expect(screen.getByText("Context almost full")).toBeTruthy()
      fireEvent.click(screen.getByRole("button", { name: "Compact" }))
      await waitFor(() => expect(fake.command).toHaveBeenCalledWith("compact", "keep code"))

      fireEvent.click(screen.getByRole("button", { name: "Open" }))
      expect(open).toHaveBeenCalledWith("https://example.com/docs", "_blank", "noopener,noreferrer")
    })
  })

  describe("the performance records", () => {
    const question = { kind: "user", itemId: "u1", text: "Name a frog", images: [], contextLabels: [] }
    const answer = { kind: "assistant", itemId: "a1", text: "A tree frog." }
    const sentQuestion = { ...question, itemId: "u2", text: "another" }

    /** `show` changes what the fake holds and renders the view again. */
    function renderInTab(isActive = true) {
      const inTab = (isInFront: boolean) => (
        <TabContext.Provider value={{ tab: { id: "tab-1" }, isActive: isInFront } as TabContextValue}><ThreadView threadId="t1" cwd="/work" /></TabContext.Provider>
      )
      const { rerender } = render(inTab(isActive))
      return { show: (change: Partial<typeof fake>, isInFront = isActive) => { Object.assign(fake, change); rerender(inTab(isInFront)) } }
    }

    const painted = () => act(() => new Promise<void>((resolve) => { requestAnimationFrame(() => setTimeout(resolve, 5)) }))

    /** The interactions recorded since the last call: hiding the page sends them and drops what still runs. */
    async function takeRecords() {
      await painted()
      vi.mocked(sendPageRecords).mockClear()
      const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true)
      document.dispatchEvent(new Event("visibilitychange"))
      hidden.mockRestore()
      return vi.mocked(sendPageRecords).mock.calls.flatMap(([records]) => records).filter(({ area }) => area === "browser.interaction")
    }
    const takeSteps = async () => (await takeRecords()).map(({ name }) => name)

    beforeEach(async () => {
      startPageRecording()
      cancelInteraction("app_load")
      await takeRecords()
    })

    it("tell when the newest messages of an opened session show, and later when all of it does", async () => {
      fake.isLoaded = false
      const { show } = renderInTab()
      startInteraction("open_session", { key: "t1" })
      await painted()
      show({ isLoaded: true, items: [question, answer], earlier: { before: "u1" } })
      await painted()
      show({ earlier: null, items: [{ ...question, itemId: "u0" }, question, answer] })

      expect((await takeRecords()).map(({ name, detail }) => [name, detail?.surface, detail?.size])).toEqual([
        ["open_session.first", "session", "1-9"], ["open_session.complete", "session", "1-9"],
      ])
    })

    it("do not call a session complete whose older messages are missing", async () => {
      fake.earlier = { before: "u1" }
      startInteraction("open_session", { key: "t1" })
      renderInTab()
      expect(await takeSteps()).toEqual(["open_session.first"])
    })

    it("tell when a session returned to shows", async () => {
      const { show } = renderInTab(false)
      startInteraction("return_session", { key: "t1" })
      await painted()
      show({}, true)
      expect(await takeSteps()).toEqual(["return_session.shown"])
    })

    it.each([
      { output: "text", change: { streaming: answer } },
      { output: "reasoning", change: { streaming: { kind: "reasoning", itemId: "r1", text: "Frogs" } } },
      { output: "a tool call", change: { items: [question, answer, sentQuestion, { kind: "toolCall", itemId: "c1", callId: "c1", toolName: "read", args: {} }] } },
    ])("tell when a sent message shows and when $output follows it", async ({ change }) => {
      fake.items = [question, answer]
      const { show } = renderInTab()
      sendText("another")
      await waitFor(() => expect(fake.send).toHaveBeenCalledWith("another", [], "prompt"))
      await painted()
      show({ status: "running", items: [question, answer, sentQuestion] })
      await painted()
      // The model began, but gave nothing yet
      show({ streaming: { kind: "assistant", itemId: "a2", text: "" } })
      await painted()
      show({ streaming: null, ...change })
      await painted()
      show({ status: "idle", streaming: null, items: [question, answer, sentQuestion, answer] })

      expect(await takeSteps()).toEqual(["send.own_message", "send.first_output"])
    })

    it.each([
      { end: "its turn ends without output", finish: (show: ReturnType<typeof renderInTab>["show"]) => show({ status: "idle" }) },
      { end: "its tab left the front", finish: (show: ReturnType<typeof renderInTab>["show"]) => show({}, false) },
    ])("drop the wait for an answer once $end", async ({ finish }) => {
      const { show } = renderInTab()
      sendText("another")
      await waitFor(() => expect(fake.send).toHaveBeenCalledWith("another", [], "prompt"))
      show({ status: "running", items: [sentQuestion] })
      await painted()
      finish(show)
      show({ status: "running", streaming: answer }, true)
      expect(await takeSteps()).toEqual(["send.own_message"])
    })

    it.each([
      { when: "while a turn runs", status: "running" as const, mode: "steer", steps: [] },
      { when: "while the agent rests", status: "idle" as const, mode: "prompt", steps: ["send.own_message", "send.first_output"] },
    ])("record a send for a message sent $when only if it starts a turn", async ({ status, mode, steps }) => {
      Object.assign(fake, { status, items: [question] })
      const { show } = renderInTab()
      sendText("another")
      await waitFor(() => expect(fake.send).toHaveBeenCalledWith("another", [], mode))
      await painted()
      show({ status: "running", items: [question, sentQuestion] })
      await painted()
      show({ streaming: answer })
      expect(await takeSteps()).toEqual(steps)
    })

    it("wait for the answer to a queued message across the end of the turn before it", async () => {
      fake.items = [question]
      const { show } = renderInTab()
      sendText("another")
      await waitFor(() => expect(fake.send).toHaveBeenCalledWith("another", [], "prompt"))
      // A turn that began meanwhile, before the message was read
      show({ status: "running", streaming: answer })
      show({ pending: [{ id: "p1", delivery: "queue", text: "another", at: "2025-01-01T00:00:00Z" }] })
      await painted()
      show({ status: "idle", streaming: null, items: [question, answer] })
      await painted()
      show({ status: "running", pending: [], items: [question, answer, sentQuestion] })
      await painted()
      show({ streaming: { ...answer, itemId: "a2" } })
      expect(await takeSteps()).toEqual(["send.own_message", "send.first_output"])
    })

    it("drop a send that failed", async () => {
      fake.send.mockRejectedValueOnce(new Error("No such thread"))
      const { show } = renderInTab()
      sendText("another")
      await screen.findByText("No such thread")
      show({ status: "running", items: [sentQuestion], streaming: answer })
      expect(await takeSteps()).toEqual([])
    })

    it("hold nothing of a view that is not in front", async () => {
      startInteraction("open_session", { key: "t1" })
      startInteraction("send")
      const { show } = renderInTab(false)
      show({ status: "running", items: [question], streaming: answer })
      expect(await takeSteps()).toEqual([])
    })
  })

  it("puts an insertion into the composer", async () => {
    const onInserted = vi.fn()
    render(<ThreadView threadId="t1" cwd="/work/pdf" insertion={{ id: 1, text: "> a quoted line" }} onInserted={onInserted} />)

    await waitFor(() => expect(onInserted).toHaveBeenCalledOnce())
    expect(draftText(composerEditor())).toBe("> a quoted line")
  })
})

describe("threadModelControls", () => {
  const piBare = {
    id: "pi-bare",
    label: "Pi",
    capabilities: [],
    models: [
      { id: "default", label: "Pi default", contextWindow: null, thinkingLevels: [] },
      { id: "anthropic/claude-haiku-4-5", label: "Claude Haiku 4.5", contextWindow: 200000, thinkingLevels: ["low"] },
    ],
  } as unknown as Harness
  const claude = {
    id: "claude-bare",
    label: "Claude",
    capabilities: [],
    models: [{ id: "claude-opus-5-5", label: "Claude Opus 5.5", contextWindow: 200000, thinkingLevels: [] }],
  } as unknown as Harness

  it("does not list Pi's inherited default model, which names no model", () => {
    const { controls } = threadModelControls([piBare], { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: null }, () => {})
    expect(controls.models.map((model) => model.name)).toEqual(["Claude Haiku 4.5"])
  })

  it("keeps the default model shown while a thread still runs on it", () => {
    const { controls } = threadModelControls([piBare], { harness: "pi-bare", model: "default", thinking: null }, () => {})
    expect(controls.model?.name).toBe("Pi default")
  })

  it("switches to a harness's first named model, not its default", () => {
    const picked: unknown[] = []
    const { harnessChoice } = threadModelControls([claude, piBare], { harness: "claude-bare", model: "claude-opus-5-5", thinking: null }, (model) => picked.push(model))
    harnessChoice?.onHarness("pi-bare")
    expect(picked).toEqual([expect.objectContaining({ harness: "pi-bare", model: "anthropic/claude-haiku-4-5" })])
  })

  it("offers a started thread only its own harness, which the engine never lets it leave", () => {
    const { harnessChoice } = threadModelControls([claude, piBare], { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: null }, () => {})
    expect(fixedHarness(harnessChoice!).harnesses.map(({ id }) => id)).toEqual(["pi-bare"])
  })
})
