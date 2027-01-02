// Tests the message box of the agent tab: what a user can type, attach and send.
import { openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { factoryView } from "@/features/pi/factory/snapFactoryView"
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { createPortal } from "react-dom"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { composerEditor, draftText, pressKey, sendText, typeInto } from "@/components/ui/__tests__/composerDriver"
import { EnclosingDocument, useSavesOnMove } from "@/features/editor/openDocuments"
import { openAgentTerminal } from "@/features/editor/ShellTerminal"
import { addComment, clearComments } from "@/components/content/passages/commentStore"
import type { SendOutcome } from "@/features/conversation/composer/ChatInput"
import { clearChips, stageChip } from "@/features/conversation/composer/composerChips"
import { deleteAttachment, fetchPiFiles, keepLocalFile, pastePiVideo, uploadFile, type PiFileScope } from "@/lib/client"
import { TabContext, type Tab } from "@/contexts/TabContext"
import { inboxOrder } from "../SessionInbox"
import { PiComposer, type Notice, type PiInsertion, type PiSubmit } from "../PiComposer"
import type { DialogRequest, ThreadCommand } from "@/lib/domain/threads"

vi.mock("../SessionInbox", () => ({ inboxOrder: vi.fn(async () => []) }))
vi.mock("@/features/editor/ShellTerminal", () => ({ openAgentTerminal: vi.fn() }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchPiFiles: vi.fn(async () => ["src/app.ts"]),
  fetchSkills: vi.fn(async () => [{ name: "repomix", description: "Regenerate the docs" }]),
  pastePiVideo: vi.fn(async (video: File) => `.pi/pastes/20261119-120000-${video.name}`),
  uploadFile: vi.fn(),
  deleteAttachment: vi.fn(async () => {}),
}))

const SESSION = "s1"
/** What every dialog request holds besides its kind and title. */
const ASKED = { session: SESSION, message: null, timeoutMs: null }

/** A `localStorage` with room for `freeChars` more characters. */
function stubNearlyFullStorage(freeChars: number) {
  const stored = new Map<string, string>()
  const usedChars = () => [...stored.values()].reduce((total, value) => total + value.length, 0)
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => {
      const usedByOthers = usedChars() - (stored.get(key)?.length ?? 0)
      if (usedByOthers + value.length > freeChars) throw new DOMException("The quota has been exceeded.", "QuotaExceededError")
      stored.set(key, value)
    },
    removeItem: (key: string) => { stored.delete(key) },
  })
}

const CODE_200_LINES = Array.from({ length: 200 }, (_, line) => `const value${line} = compute(${line})`).join("\n")

/** A clipboard like Obsidian's (Electron): the text as `text/plain` and `text/html` string items, no files. */
function plainAndHtmlClipboard(text: string) {
  const html = `<pre><code>${text}</code></pre>`
  const byType: Record<string, string> = { "text/plain": text, "text/html": html }
  const items = Object.keys(byType).map((type) => ({ kind: "string", type, getAsFile: () => null }))
  return { files: [], items, types: Object.keys(byType), getData: (type: string) => byType[type] ?? "" }
}

interface ComposerUpdate { disabled: boolean; insertion: PiInsertion | null; dialog?: DialogRequest; commands?: ThreadCommand[]; areCommandsLoading?: boolean }

function renderComposer({ running = false, disabled = false, onAbort = vi.fn(async () => [] as string[]), files = { repo: "repo" } as PiFileScope, insertion = null as PiInsertion | null, onInserted = vi.fn(), statusLines = {} as Record<string, string> } = {}) {
  const onSubmit = vi.fn<(submit: PiSubmit) => void | Promise<SendOutcome>>()
  const onAnswerDialog = vi.fn()
  const element = (props: ComposerUpdate) => (
    <PiComposer
      sessionKey={SESSION}
      files={files}
      running={running}
      disabled={props.disabled}
      commands={props.commands ?? []}
      areCommandsLoading={props.areCommandsLoading}
      dialog={props.dialog}
      notices={[]}
      statusLines={statusLines}
      insertion={props.insertion}
      onInserted={onInserted}
      onSubmit={onSubmit}
      onAbort={onAbort}
      onAnswerDialog={onAnswerDialog}
    />
  )
  const { rerender } = render(element({ disabled, insertion }))
  const textbox = composerEditor()
  const send = (text: string, keys: { altKey?: boolean } = {}) => sendText(textbox, text, keys)
  const update = (props: ComposerUpdate) => rerender(element(props))
  return { onSubmit, onAnswerDialog, onAbort, onInserted, textbox, send, update }
}

/** A comment on a document that waits in the composer for the next message. */
function addWaitingComment() {
  act(() => {
    addComment(`pi:${SESSION}`, { document: { key: "a", name: "a.md", isReadable: false }, anchor: { quote: "q", before: "", after: "", at: 0, hash: "h" }, text: "quoted", lines: null, note: "shorter" })
  })
}

describe("PiComposer", () => {
  afterEach(() => {
    cleanup()
    clearChips(`pi:${SESSION}`)
    clearComments(`pi:${SESSION}`)
    vi.unstubAllGlobals()
  })

  it("queues a follow-up with Alt+Enter, and the next Ctrl+Enter steers again", async () => {
    const { onSubmit, send } = renderComposer({ running: true })
    send("then summarize", { altKey: true })
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ mode: "followUp" })))
    send("and this")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: "and this" }, mode: "steer" })))
  })

  it("steps through the inbox with Ctrl+Enter and Alt+Enter on an empty composer, and stops at its end", async () => {
    const row = (threadId: string) => ({ key: threadId, thread: { threadId, cwd: "/git/proj" } }) as Awaited<ReturnType<typeof inboxOrder>>[number]
    vi.mocked(inboxOrder).mockResolvedValue([row("before"), row("front"), row("after")])
    const opened = vi.fn()
    const onSubmit = vi.fn(async () => "sent" as const)
    const piItem = (threadId: string) => ({ kind: "pi", path: "proj", projectSlug: null, pi: { threadId, repo: "/git/proj" } })
    const inTab = (threadId: string, { dialog, item = piItem(threadId) }: { dialog?: DialogRequest; item?: object } = {}) => {
      return <TabContext.Provider value={fakeTabContext({ workspaceItem: item as Tab["workspaceItem"] }, { setWorkspaceItem: (item) => opened(item?.pi?.threadId) })}>
        <PiComposer leading={createPortal(<button type="button">In a dialog</button>, document.body)} sessionKey={SESSION} files={{ repo: "repo" }} running={false} disabled={false} commands={[]} notices={[]} dialog={dialog} statusLines={{}} insertion={null} onInserted={vi.fn()} onSubmit={onSubmit} onAbort={async () => []} onAnswerDialog={vi.fn()} />
      </TabContext.Provider>
    }
    const { rerender } = render(inTab("front"))
    // A dialog opened from the composer row, elsewhere in the page
    await act(async () => { fireEvent.keyDown(screen.getByRole("button", { name: "In a dialog" }), { key: "Enter", ctrlKey: true }) })
    expect(opened).not.toHaveBeenCalled()
    const press = (keys: { ctrlKey?: boolean; altKey?: boolean }) => act(async () => { pressKey(composerEditor(), "Enter", keys) })
    await press({ ctrlKey: true })
    expect(opened).toHaveBeenLastCalledWith("after")
    await press({ altKey: true })
    expect(opened).toHaveBeenLastCalledWith("before")
    rerender(inTab("after"))
    await press({ ctrlKey: true })
    expect(opened).toHaveBeenCalledTimes(2)
    expect(onSubmit).not.toHaveBeenCalled()

    // A key held down
    rerender(inTab("front"))
    await act(async () => { fireEvent.keyDown(composerEditor(), { key: "Enter", ctrlKey: true, repeat: true }) })
    expect(opened).toHaveBeenCalledTimes(2)
    expect(onSubmit).not.toHaveBeenCalled()

    // The chat docked at a document, and a dialog of the agent, keep the tab
    for (const kept of [inTab("front", { item: { kind: "workbench", path: "/git/proj/a.md", projectSlug: null } }), inTab("front", { dialog: { ...ASKED, requestId: "d", kind: "confirm", title: "Go on?" } })]) {
      rerender(kept)
      await press({ ctrlKey: true })
      await press({ altKey: true })
      expect(opened).toHaveBeenCalledTimes(2)
    }

    rerender(inTab("after"))
    typeInto(composerEditor(), "hello")
    await press({ ctrlKey: true })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce())
    expect(opened).toHaveBeenCalledTimes(2)
  })

  describe("Ctrl+Enter with a draft", () => {
    type Rows = Awaited<ReturnType<typeof inboxOrder>>
    const row = (threadId: string) => ({ key: threadId, thread: { threadId, cwd: "/git/proj" } }) as Rows[number]

    function renderInTab() {
      const opened = vi.fn()
      const sending = Promise.withResolvers<SendOutcome>()
      const onSubmit = vi.fn(() => sending.promise)
      vi.mocked(inboxOrder).mockResolvedValue([row("front"), row("after")])
      const workspaceItem: Tab["workspaceItem"] = { kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "front", repo: "/git/proj" } }
      const { unmount } = render(<TabContext.Provider value={fakeTabContext({ workspaceItem }, { setWorkspaceItem: (item) => opened(item?.pi?.threadId) })}>
        <PiComposer sessionKey={SESSION} files={{ repo: "repo" }} running={false} disabled={false} commands={[]} notices={[]} dialog={undefined} statusLines={{}} insertion={null} onInserted={vi.fn()} onSubmit={onSubmit} onAbort={async () => []} onAnswerDialog={vi.fn()} />
      </TabContext.Provider>)
      const press = (keys: { ctrlKey?: boolean }) => act(async () => { pressKey(composerEditor(), "Enter", keys) })
      const settle = (outcome: SendOutcome) => act(async () => sending.resolve(outcome))
      return { opened, onSubmit, press, settle, unmount }
    }

    it("opens the session that was next before the send, once it is sent", async () => {
      const { opened, onSubmit, press, settle } = renderInTab()
      typeInto(composerEditor(), "hello")
      await press({ ctrlKey: true })
      expect(onSubmit).toHaveBeenCalledOnce()
      expect(opened).not.toHaveBeenCalled()
      vi.mocked(inboxOrder).mockResolvedValue([row("after"), row("front"), row("other")])
      await settle("sent")
      expect(opened).toHaveBeenCalledExactlyOnceWith("after")
    })

    it("stays with Enter alone", async () => {
      const { opened, press, settle } = renderInTab()
      typeInto(composerEditor(), "hello")
      await press({})
      await settle("sent")
      expect(opened).not.toHaveBeenCalled()
    })

    it("stays when the send is refused, with the draft back", async () => {
      const { opened, press, settle } = renderInTab()
      typeInto(composerEditor(), "hello")
      await press({ ctrlKey: true })
      await settle("refused")
      expect(opened).not.toHaveBeenCalled()
      expect(draftText(composerEditor())).toBe("hello")
    })

    it("stays when the user typed on meanwhile", async () => {
      const { opened, press, settle } = renderInTab()
      typeInto(composerEditor(), "hello")
      await press({ ctrlKey: true })
      typeInto(composerEditor(), "one more thing")
      await settle("sent")
      expect(opened).not.toHaveBeenCalled()
    })

    it("takes no tab the user has left the session in meanwhile", async () => {
      const { opened, press, settle, unmount } = renderInTab()
      typeInto(composerEditor(), "hello")
      await press({ ctrlKey: true })
      unmount()
      await settle("sent")
      expect(opened).not.toHaveBeenCalled()
    })

    it.each([true, false])("opens the next session only once a file edited in this one is stored: %s", async (isStored) => {
      const stored = Promise.withResolvers<boolean>()
      function DiffEditor() {
        useSavesOnMove("checkout-diff:front", () => stored.promise)
        return null
      }
      render(<EnclosingDocument path="front"><DiffEditor /></EnclosingDocument>)
      const { opened, press } = renderInTab()
      await press({ ctrlKey: true })
      expect(opened).not.toHaveBeenCalled()
      await act(async () => stored.resolve(isStored))
      expect(opened.mock.calls).toEqual(isStored ? [["after"]] : [])
    })

    it("sends no draft while the key is held on from the session before", async () => {
      const { onSubmit } = renderInTab()
      typeInto(composerEditor(), "an unfinished draft")
      await act(async () => { fireEvent.keyDown(composerEditor(), { key: "Enter", ctrlKey: true, repeat: true }) })
      expect(onSubmit).not.toHaveBeenCalled()
    })
  })

  it("stays in the session while an upload runs, also one started while the inbox was read", async () => {
    const row = (threadId: string) => ({ key: threadId, thread: { threadId, cwd: "/git/proj" } }) as Awaited<ReturnType<typeof inboxOrder>>[number]
    const rows = [row("front"), row("after")]
    const opened = vi.fn()
    const workspaceItem: Tab["workspaceItem"] = { kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "front", repo: "/git/proj" } }
    render(<TabContext.Provider value={fakeTabContext({ workspaceItem }, { setWorkspaceItem: opened })}>
      <PiComposer sessionKey={SESSION} files={{ repo: "repo" }} running={false} disabled={false} commands={[]} notices={[]} dialog={undefined} statusLines={{}} insertion={null} onInserted={vi.fn()} onSubmit={vi.fn()} onAbort={async () => []} onAnswerDialog={vi.fn()} />
    </TabContext.Provider>)
    const press = (keys: { ctrlKey?: boolean; altKey?: boolean }) => act(async () => { pressKey(composerEditor(), "Enter", keys) })

    const { promise: inboxAnswer, resolve: answerInbox } = Promise.withResolvers<typeof rows>()
    vi.mocked(inboxOrder).mockReturnValueOnce(inboxAnswer)
    await press({ ctrlKey: true })
    vi.mocked(pastePiVideo).mockReturnValueOnce(new Promise(() => {}))
    const clip = new File(["v"], "clip.mp4", { type: "video/mp4" })
    await act(async () => { fireEvent.paste(composerEditor(), { clipboardData: { files: [clip], items: [], getData: () => "" } }) })
    await act(async () => answerInbox(rows))
    expect(opened).not.toHaveBeenCalled()

    vi.mocked(inboxOrder).mockResolvedValue(rows)
    await press({ ctrlKey: true })
    await press({ altKey: true })
    expect(opened).not.toHaveBeenCalled()
  })

  it("aborts with Esc while running and takes the queued messages back into the draft", async () => {
    const onAbort = vi.fn(async () => ["queued steer"])
    const { textbox } = renderComposer({ running: true, onAbort })
    typeInto(textbox, "draft")
    await act(async () => {
      pressKey(textbox, "Escape")
    })
    expect(onAbort).toHaveBeenCalledOnce()
    await waitFor(() => expect(draftText(textbox)).toBe("queued steer\n\ndraft"))
  })

  it("leaves Esc to an open mode while running, so that closing the factory never stops the turn", () => {
    const { onAbort, textbox } = renderComposer({ running: true })
    act(() => openViews.set([{ id: "mode", kind: factoryView.kind, path: "", projectSlug: null, rect: { x: 0, y: 0, width: 1, height: 1 }, dockedIn: SIDEBAR_DOCK }]))
    pressKey(textbox, "Escape")
    expect(onAbort).not.toHaveBeenCalled()
    act(() => openViews.set([]))
    pressKey(textbox, "Escape")
    expect(onAbort).toHaveBeenCalledOnce()
  })

  it("stops the turn with Esc from a floating window although a mode is open, which leaves that key alone", () => {
    const { onAbort, textbox } = renderComposer({ running: true })
    const rect = { x: 0, y: 0, width: 1, height: 1 }
    textbox.closest("body > div")!.setAttribute("data-key-scope", "window")
    act(() => openViews.set([
      { id: "mode", kind: factoryView.kind, path: "", projectSlug: null, rect, dockedIn: SIDEBAR_DOCK },
      { id: "window", kind: "document", path: "a.md", projectSlug: null, rect, dockedIn: null },
    ]))
    pressKey(textbox, "Escape")
    expect(onAbort).toHaveBeenCalledOnce()
    act(() => openViews.set([]))
  })

  it("opens the terminal on its own thread's processes from the running control", () => {
    renderComposer({ statusLines: { "agent-proc": "1 running" } })
    fireEvent.click(screen.getByRole("button", { name: "1 running" }))
    expect(openAgentTerminal).toHaveBeenCalledExactlyOnceWith(SESSION)
  })

  it("leaves Esc alone while idle", () => {
    const { onAbort, textbox } = renderComposer()
    pressKey(textbox, "Escape")
    expect(onAbort).not.toHaveBeenCalled()
  })

  it("keeps staged chips out of a ! command and staged for the next message", async () => {
    const { onSubmit, send } = renderComposer()
    act(() => {
      stageChip(`pi:${SESSION}`, { label: "selection", text: "chip body" })
    })
    send("!make test")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "bash", command: "make test", excludeFromContext: false } })))
    send("explain the failure")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: "explain the failure\n\nchip body" } })))
  })

  it("keeps comments out of a ! command and waiting for the next message", async () => {
    const { onSubmit, send } = renderComposer()
    addWaitingComment()
    send("!make test")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "bash", command: "make test", excludeFromContext: false } })))
    await waitFor(() => expect(screen.getByRole("region", { name: "Comments" })).toHaveTextContent("1 comment"))
    send("go on")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: "go on\n\nComments on a.md:\n\n1. On:\n   > quoted\n\n   shorter" } })))
  })

  it("keeps comments out of a ! command with a pasted video", async () => {
    const { onSubmit, send, textbox } = renderComposer()
    addWaitingComment()
    fireEvent.paste(textbox, { clipboardData: { files: [new File(["v"], "clip.mp4", { type: "video/mp4" })], items: [], getData: () => "" } })
    await screen.findByText("clip.mp4")
    send("!ffprobe")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "bash", command: "ffprobe @.pi/pastes/20261119-120000-clip.mp4", excludeFromContext: false } })))
  })

  it("keeps comments out of the instructions of /compact", async () => {
    const { onSubmit, send } = renderComposer()
    addWaitingComment()
    send("/compact keep the numbers")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "compact", instructions: "keep the numbers" } })))
    await waitFor(() => expect(screen.getByRole("region", { name: "Comments" })).toHaveTextContent("1 comment"))
  })

  it("answers an open question only with typed text while comments wait", async () => {
    const { onAnswerDialog, textbox, send, update } = renderComposer()
    addWaitingComment()
    update({ disabled: false, insertion: null, dialog: { ...ASKED, requestId: "d1", kind: "input", title: "Which branch?", placeholder: null, prefill: null, multiline: false } })
    await act(async () => { pressKey(textbox, "Enter", { ctrlKey: true }) })
    expect(onAnswerDialog).not.toHaveBeenCalled()
    expect(screen.getByRole("region", { name: "Comments" })).toHaveTextContent("1 comment")
    send("main")
    await waitFor(() => expect(onAnswerDialog).toHaveBeenCalledExactlyOnceWith("d1", { value: "main" }))
    await waitFor(() => expect(screen.getByRole("region", { name: "Comments" })).toHaveTextContent("1 comment"))
  })

  it.each([
    { outcome: "refused", settle: () => Promise.resolve<SendOutcome>("refused") },
    { outcome: "rejected", settle: () => Promise.reject(new Error("backend down")) },
  ])("keeps a staged chip once when a ! command is $outcome", async ({ settle }) => {
    const { onSubmit, textbox, send } = renderComposer()
    onSubmit.mockImplementationOnce(settle)
    act(() => {
      stageChip(`pi:${SESSION}`, { label: "selection", text: "chip body" })
    })
    send("!make test")
    await waitFor(() => expect(draftText(textbox)).toBe("!make test"))
    expect(screen.getAllByRole("button", { name: "Edit selection" })).toHaveLength(1)
    send("explain the failure")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: "explain the failure\n\nchip body" } })))
  })

  it("sends the staged chip with a prompt while a ! command still runs, and does not stage it again when that command is refused", async () => {
    const command = Promise.withResolvers<SendOutcome>()
    const { onSubmit, textbox, send } = renderComposer()
    onSubmit.mockReturnValueOnce(command.promise)
    act(() => {
      stageChip(`pi:${SESSION}`, { label: "selection", text: "chip body" })
    })
    send("!make test")
    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce())
    send("explain the failure")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: "explain the failure\n\nchip body" } })))
    await act(async () => command.resolve("refused"))
    expect(draftText(textbox)).toBe("!make test")
    expect(screen.queryByRole("button", { name: "Edit selection" })).toBeNull()
  })

  it("completes @ with the files of a chat's folder", async () => {
    vi.useFakeTimers()
    try {
      const { textbox } = renderComposer({ files: { cwd: "/work/markdown" } })
      expect(fetchPiFiles).toHaveBeenLastCalledWith({ cwd: "/work/markdown" })
      await act(() => vi.advanceTimersByTimeAsync(0))
      textbox.focus()
      typeInto(textbox, "@app")
      await act(() => vi.advanceTimersByTimeAsync(100))
      expect(screen.getByRole("option", { name: /src\/app\.ts/ })).toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it("completes $ with the user's skill library, also without a session's commands", async () => {
    vi.useFakeTimers()
    try {
      const { textbox } = renderComposer()
      await act(() => vi.advanceTimersByTimeAsync(0))
      textbox.focus()
      typeInto(textbox, "$repo")
      await act(() => vi.advanceTimersByTimeAsync(100))
      expect(screen.getByRole("option", { name: /\$repomix.*Regenerate the docs/ })).toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it("says in the / menu that the thread's commands load, and shows them once they arrived", async () => {
    const { textbox, update } = renderComposer()
    update({ disabled: false, insertion: null, areCommandsLoading: true })
    textbox.focus()
    typeInto(textbox, "/dep")
    expect(await screen.findByText("Loading the thread's commands…")).toBeInTheDocument()

    update({ disabled: false, insertion: null, commands: [{ name: "deploy", description: "", source: "extension" }] })

    expect(await screen.findByRole("option", { name: /\/deploy/ })).toBeInTheDocument()
    expect(screen.queryByText("Loading the thread's commands…")).toBeNull()
  })

  it("appends an insertion to the draft once the composer is enabled, once per id", async () => {
    const insertion: PiInsertion = { id: 1, text: "notes.md:3-4\n> quoted" }
    const { textbox, onInserted, update } = renderComposer({ disabled: true, insertion })
    expect(draftText(textbox)).toBe("")
    expect(onInserted).not.toHaveBeenCalled()

    update({ disabled: false, insertion })
    await waitFor(() => expect(draftText(textbox)).toBe("notes.md:3-4\n> quoted"))
    expect(onInserted).toHaveBeenCalledOnce()
    update({ disabled: false, insertion: { ...insertion } })
    expect(draftText(textbox)).toBe("notes.md:3-4\n> quoted")
  })

  it("stages a labelled insertion as a chip that joins the next prompt", async () => {
    const { onSubmit, send, onInserted } = renderComposer({ insertion: { id: 2, label: "slide 3", text: "\\begin{frame}" } })
    await waitFor(() => expect(onInserted).toHaveBeenCalledOnce())
    send("tighten this")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: "tighten this\n\n\\begin{frame}" } })))
  })

  it("takes the plain text of a clipboard that also holds html: a large one as a chip, a small one left to the editor", async () => {
    stubNearlyFullStorage(0)
    const { onSubmit, textbox, send } = renderComposer()
    fireEvent.paste(textbox, { clipboardData: plainAndHtmlClipboard("short note") })
    expect(draftText(textbox)).toBe("short note")
    fireEvent.paste(textbox, { clipboardData: plainAndHtmlClipboard(CODE_200_LINES) })
    expect(screen.getByText(/pasted text · 200 lines/)).toBeInTheDocument()
    send("review this")
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: `review this\n\n${CODE_200_LINES}` } })))
  })

  it("keeps text typed past what localStorage still holds and sends all of it", async () => {
    stubNearlyFullStorage(100)
    const longText = "x".repeat(5000)
    const { onSubmit, textbox, send } = renderComposer()
    typeInto(textbox, longText)
    expect(draftText(textbox)).toBe(longText)
    send(longText)
    await waitFor(() => expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ action: { kind: "prompt", text: longText } })))
    expect(draftText(textbox)).toBe("")
  })

  it("attaches a pasted, dropped or inserted video and mentions its stored path at send", async () => {
    const clip = new File(["v"], "clip.mp4", { type: "video/mp4" })
    const { textbox, update, onSubmit } = renderComposer()
    typeInto(textbox, "what happens in")
    fireEvent.paste(textbox, { clipboardData: { files: [clip], items: [], getData: () => "" } })
    await waitFor(() => expect(pastePiVideo).toHaveBeenLastCalledWith(clip, { repo: "repo" }))
    const dropped = new File(["v"], "drop.webm", { type: "video/webm" })
    fireEvent.drop(textbox, { dataTransfer: { files: [dropped], types: ["Files"] } })
    const inserted = new File(["v"], "clip.mp4", { type: "video/mp4" })
    update({ disabled: false, insertion: { id: 3, text: "", files: [inserted] } })

    expect(await screen.findByRole("button", { name: "Preview clip.mp4 (2)" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Preview drop.webm" })).toBeInTheDocument()
    expect(draftText(textbox)).toBe("what happens in")
    pressKey(textbox, "Enter", { ctrlKey: true })

    await waitFor(() => expect(onSubmit).toHaveBeenCalled())
    expect(onSubmit.mock.calls[0][0]).toMatchObject({
      action: { kind: "prompt", text: "what happens in @.pi/pastes/20261119-120000-clip.mp4 @.pi/pastes/20261119-120000-drop.webm @.pi/pastes/20261119-120000-clip.mp4" },
      images: [],
    })
  })

  it("shows why a video could not be stored", async () => {
    vi.mocked(pastePiVideo).mockRejectedValueOnce(new Error("Videos are at most 200 MB"))
    const { textbox } = renderComposer()
    fireEvent.paste(textbox, { clipboardData: { files: [new File(["v"], "big.mp4", { type: "video/mp4" })], items: [], getData: () => "" } })
    expect(await screen.findByRole("alert")).toHaveTextContent("Videos are at most 200 MB")
    expect(draftText(textbox)).toBe("")
  })

  it("refuses a file that is neither image nor video at attach, paste and drop", async () => {
    const doc = new File(["d"], "notes.pdf", { type: "application/pdf" })
    const { textbox } = renderComposer()
    fireEvent.paste(textbox, { clipboardData: { files: [doc], items: [], getData: () => "" } })
    expect(await screen.findByRole("alert")).toHaveTextContent("notes.pdf")
    cleanup()
    const second = renderComposer()
    fireEvent.drop(second.textbox, { dataTransfer: { files: [doc], types: ["Files"] } })
    expect(await screen.findByRole("alert")).toHaveTextContent("notes.pdf")
    cleanup()
    const third = renderComposer()
    third.update({ disabled: false, insertion: { id: 9, text: "", files: [doc] } })
    expect(await screen.findByRole("alert")).toHaveTextContent("notes.pdf")
    expect(screen.queryByText("notes.pdf", { selector: "button *" })).toBeNull()
  })

  it.each([
    { text: "/compact", notice: "/compact takes no images" },
    { text: "!make test", notice: "A shell command takes no images" },
  ])("refuses $text with an image and keeps both, then sends a message without the image", async ({ text, notice }) => {
    const attachment = { name: "img-01.png", mime: "image/png", url: "/api/files/chat/c1/att/img-01.png", active: true }
    keepLocalFile(attachment.url, new File(["frog"], attachment.name, { type: attachment.mime }))
    const { onSubmit, textbox, send } = renderComposer({ insertion: { id: 10, text: "", attachments: [attachment] } })
    const removeImage = await screen.findByRole("button", { name: "Remove img-01.png" })

    send(text)
    expect(await screen.findByText(notice)).toBeInTheDocument()
    await waitFor(() => expect(draftText(textbox)).toBe(text))
    expect(screen.getByRole("button", { name: "Preview img-01.png" })).toBeInTheDocument()
    expect(onSubmit).not.toHaveBeenCalled()

    fireEvent.click(removeImage.isConnected ? removeImage : screen.getByRole("button", { name: "Remove img-01.png" }))
    send("hello")
    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith({ action: { kind: "prompt", text: "hello" }, images: [], mode: "steer" }))
    expect(screen.queryByText(notice)).toBeNull()
  })

  it("keeps an attached image of the same name when a failed message's image comes back", async () => {
    const imageOfChat = (chatId: string) => ({ name: "img-01.png", mime: "image/png", url: `/api/files/chat/${chatId}/att/img-01.png`, active: true })
    const { update } = renderComposer({ insertion: { id: 11, text: "", attachments: [imageOfChat("own")] } })
    await screen.findByRole("button", { name: "Preview img-01.png" })
    update({ disabled: false, insertion: { id: 12, text: "", attachments: [imageOfChat("launching")] } })
    expect(await screen.findAllByRole("button", { name: /^Preview img-01( \(2\))?\.png$/ })).toHaveLength(2)
  })

  it("keeps a returned image when a new upload of the same name follows, each removable on its own", async () => {
    const imageOfChat = (chatId: string) => ({ name: "img-01.png", mime: "image/png", url: `/api/files/chat/${chatId}/att/img-01.png`, active: true })
    vi.mocked(uploadFile).mockResolvedValueOnce(imageOfChat("own"))
    const { textbox } = renderComposer({ insertion: { id: 13, text: "", attachments: [imageOfChat("launching")] } })
    await screen.findByRole("button", { name: "Preview img-01.png" })

    const screenshot = new File(["s"], "shot.png", { type: "image/png" })
    fireEvent.paste(textbox, { clipboardData: { files: [screenshot], items: [{ type: "image/png", getAsFile: () => screenshot }], getData: () => "" } })
    expect(await screen.findByRole("button", { name: "Preview img-01 (2).png" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Remove img-01.png" }))
    await waitFor(() => expect(screen.queryByRole("button", { name: "Preview img-01.png" })).toBeNull())
    expect(screen.getByRole("button", { name: "Preview img-01 (2).png" })).toBeInTheDocument()
  })

  it("deletes the upload of an image taken out of the draft, also when its upload still ran", async () => {
    const upload = (name: string) => ({ name, mime: "image/png", url: `https://host/api/assets/attachment/chat/pi%3As1/${name}`, active: true })
    const { promise: stored, resolve: finishUpload } = Promise.withResolvers<ReturnType<typeof upload>>()
    vi.mocked(uploadFile).mockReturnValueOnce(stored)
    const { textbox } = renderComposer({ insertion: { id: 14, text: "", attachments: [upload("img-01.png")] } })

    fireEvent.click(await screen.findByRole("button", { name: "Remove img-01.png" }))
    expect(deleteAttachment).toHaveBeenLastCalledWith("pi:s1", "img-01.png", null)

    const screenshot = new File(["s"], "shot.png", { type: "image/png" })
    fireEvent.paste(textbox, { clipboardData: { files: [screenshot], items: [{ type: "image/png", getAsFile: () => screenshot }], getData: () => "" } })
    fireEvent.click(await screen.findByRole("button", { name: /^(Remove|Cancel).*shot\.png/ }))
    await act(async () => finishUpload(upload("img-02.png")))
    expect(deleteAttachment).toHaveBeenLastCalledWith("pi:s1", "img-02.png", null)
  })

  it("does not offer the OCR drawing, whose markdown output it would refuse", () => {
    renderComposer()
    fireEvent.click(screen.getByRole("button", { name: "Add attachment" }))
    expect(screen.getByRole("menuitem", { name: "Drawing" })).toBeTruthy()
    expect(screen.queryByRole("menuitem", { name: "Drawing (OCR)" })).toBeNull()
  })

  describe("focus in the draft", () => {
    // jsdom lacks `isContentEditable`, which every shortcut's text-field check reads; browsers set it on the editor's content
    beforeAll(() => {
      Object.defineProperty(HTMLElement.prototype, "isContentEditable", {
        configurable: true,
        get(this: HTMLElement) { return this.closest("[contenteditable='true']") !== null },
      })
    })
    afterAll(() => { Reflect.deleteProperty(HTMLElement.prototype, "isContentEditable") })

    it("focuses the draft for an insertion", async () => {
      const { textbox: draft, update } = renderComposer()
      expect(draft).not.toHaveFocus()

      update({ disabled: false, insertion: { id: 1, text: "notes.md:3\n> quoted" } })

      await waitFor(() => expect(draftText(draft)).toBe("notes.md:3\n> quoted"))
      expect(draft).toHaveFocus()
    })

    it("focuses the draft when an extension opens a picker", () => {
      const { textbox: draft, update } = renderComposer()
      expect(draft).not.toHaveFocus()

      update({ disabled: false, insertion: null, dialog: { ...ASKED, requestId: "d1", kind: "select", title: "Pick a branch", options: ["main", "dev"] } })

      expect(screen.getByRole("listbox", { name: "Pick a branch" })).toBeInTheDocument()
      expect(draft).toHaveFocus()
    })

    it("leaves a typed f to the draft instead of opening the click hints", () => {
      const uninstallHints = installClickHints()
      try {
        const { textbox: draft } = renderComposer()
        draft.focus()

        const isLeftToTheEditor = pressKey(draft, "f")

        expect(isLeftToTheEditor).toBe(true)
        expect(document.querySelector(".gc-hints")).toBeNull()
        expect(draft).toHaveFocus()
      } finally {
        uninstallHints()
      }
    })
  })
})

describe("a composer notice", () => {
  const renderNotices = (notices: Notice[]) => render(
    <PiComposer sessionKey={SESSION} files={{ repo: "repo" }} running={false} disabled commands={[]} dialog={undefined}
      notices={notices} statusLines={{}} onSubmit={() => {}} onAbort={async () => []} onAnswerDialog={() => {}} />,
  )

  it("offers its action as a button", () => {
    const run = vi.fn()
    renderNotices([{ id: "held", text: "Held", tone: "info", action: { label: "Open here", run } }])
    fireEvent.click(screen.getByRole("button", { name: "Open here" }))
    expect(run).toHaveBeenCalledOnce()
  })

  it("disables a disabled action", () => {
    renderNotices([{ id: "held", text: "Held", tone: "info", action: { label: "Open here", run: () => {}, disabled: true } }])
    expect(screen.getByRole("button", { name: "Open here" })).toBeDisabled()
  })

  it("shows no button without an action", () => {
    renderNotices([{ id: "plain", text: "Plain", tone: "info" }])
    expect(screen.getByRole("status")).toHaveTextContent("Plain")
    expect(screen.queryByRole("button", { name: "Open here" })).toBeNull()
  })
})
