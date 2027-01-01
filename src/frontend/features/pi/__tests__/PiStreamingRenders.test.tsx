// Tests of what a Pi tab and its transcript render again while an answer streams, on typed keys and on a switch of tabs, with the backend faked.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { Profiler, type ComponentProps } from "react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { TranscriptItem } from "@/lib/domain/threads"
import { liveThread, type ThreadItem, type Transcript } from "@/lib/client"
import { TabContext, TabProvider } from "@/contexts/TabContext"
import { PiTab } from "../PiTab"
import { ThreadTranscript } from "../ThreadTranscript"
import { ThreadView } from "../ThreadView"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { composerEditor, typeBurst } from "@/components/ui/__tests__/composerDriver"
import { backend, bodiesOf, installFakeThreadBackend, PI_HARNESS, resetFakeThreadBackend, socket, type ThreadSocket } from "@/__tests__/threadBackend"
import { assistantItem, threadSummary, userItem } from "@/__tests__/threadFixtures"
import { PI_MODEL_PROPS } from "./piFixtures"

const { renders, stable } = vi.hoisted(() => ({
  renders: new Map<string, number>(),
  // One lasting object each, like the real providers'
  stable: {
    enabledTools: { enabledTools: [], toggleTool: () => {} },
    settings: { ocrModel: "" },
    neovim: { available: false, enabled: false, setPreferred: () => {} },
    openFile: () => {},
  },
}))
const count = vi.hoisted(() => (key: string) => { renders.set(key, (renders.get(key) ?? 0) + 1) })
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content }: { content: string }) => {
    count(content)
    return <div>{content}</div>
  },
}))

// A Pi tab on a live thread: the network and socket faked (`installFakeThreadBackend`), the app-wide providers stubbed
vi.mock("@/hooks/useResource", async (importOriginal) =>
  (await import("@/__tests__/unreadResources")).unreadResources(await importOriginal<typeof import("@/hooks/useResource")>()))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => stable.settings,
  useNeovimSetting: () => stable.neovim,
}))
vi.mock("@/features/editor/FilePanel", () => ({ usePanelView: () => ({ isShown: false, open: () => {}, close: () => {}, toggle: () => {} }), useOpenFile: () => stable.openFile, useRevealPanelTab: () => () => {}, usePanelTabShown: () => false, PanelLauncher: () => null }))

vi.mock("@/features/settings/ModelDropdown", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/features/settings/ModelDropdown")>()
  return { ...actual, ModelDropdown: (props: ComponentProps<typeof actual.ModelDropdown>) => { count("ModelDropdown"); return <actual.ModelDropdown {...props} /> } }
})
vi.mock("../PiComposer", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../PiComposer")>()
  return { ...actual, PiComposer: (props: ComponentProps<typeof actual.PiComposer>) => { count("PiComposer"); return <Profiler id="composer" onRender={() => count("inside PiComposer")}><actual.PiComposer {...props} /></Profiler> } }
})

const noop = () => {}

/** Several, to tell a stray render from one per frame. */
const STREAMED_FRAMES = 10
const SETTLED_TURNS = 5

/** A Pi tab on a running thread with settled turns and a live prompt; answers the thread's socket. */
async function streamingTab(threadId: string) {
  const settledItems = Array.from({ length: SETTLED_TURNS }, (_, index): TranscriptItem[] => [
    userItem(`u${index}`, `t${index}`, `Prompt ${index}`),
    assistantItem(`a${index}`, `t${index}`, `Answer ${index}`),
  ]).flat()
  const items = [...settledItems, userItem("u-live", "t-live", "Prompt live")]
  backend.threads.set(threadId, { summary: threadSummary(threadId, { status: "running" }), items })
  const topBar = document.body.appendChild(document.createElement("div"))
  const slots = { thinking: topBar.appendChild(document.createElement("div")), model: topBar.appendChild(document.createElement("div")), usage: topBar.appendChild(document.createElement("div")), brainstorm: null, panels: null }
  const tabWhile = (isActive: boolean) => (
    <TabContext.Provider value={fakeTabContext({}, { isActive })}>
      <PiTab onFolder={() => {}} onOpenThread={() => {}} view={{ repo: "/w/repo", threadId }} onViewChange={noop} modelProps={PI_MODEL_PROPS} slots={slots} />
    </TabContext.Provider>
  )
  const { rerender } = render(tabWhile(true))
  const threadSocket = socket()
  await waitFor(() => expect(renders.get(`Answer ${SETTLED_TURNS - 1}`)).toBeGreaterThan(0))
  await waitFor(() => expect(renders.get("ModelDropdown")).toBeGreaterThan(0))
  // What stands beside the transcript is read after the first paint, and renders the tab once more
  await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
  await act(async () => {})
  return { thread: threadSocket, setActive: (isActive: boolean) => rerender(tabWhile(isActive)) }
}

function toolOutputOf(threadId: string, callId: string): string | undefined {
  const { items } = liveThread(threadId).store.get().thread.transcript
  const call = items.find((item) => item.kind === "toolCall" && item.callId === callId)
  return call?.kind === "toolCall" ? call.result?.content : undefined
}

/** Sends the next frame of a stream and waits until it arrived. */
type StreamStep = () => Promise<void>

/** Text deltas that grow the live turn's answer. */
function deltaStream(thread: ThreadSocket, threadId: string): StreamStep {
  let answer = ""
  return async () => {
    answer += "b"
    thread.emit(threadId, { type: "item.updated", item: assistantItem("a-live", "t-live", answer) })
    await waitFor(() => expect(renders.get(answer)).toBeGreaterThan(0))
  }
}

/** Starts a tool call in the live turn and streams its output. */
function toolOutputStream(thread: ThreadSocket, threadId: string): StreamStep {
  thread.emit(threadId, { type: "item.added", item: { id: "bash-1", turn: "t-live", at: "", type: "tool_call", callId: "bash-1", name: "bash", input: { command: "make" } } })
  let line = 0
  return async () => {
    const output = `line ${++line}`
    thread.emit(threadId, { type: "item.updated", item: { id: "bash-1:result", turn: "t-live", at: "", type: "tool_result", callId: "bash-1", output, isError: false } })
    await waitFor(() => expect(toolOutputOf(threadId, "bash-1")).toBe(output))
    await act(async () => {})
  }
}

/** `toolOutputStream` with the tool call opened, each step waiting until its output shows. */
async function shownToolOutputStream(thread: ThreadSocket, threadId: string): Promise<StreamStep> {
  const sendOutput = toolOutputStream(thread, threadId)
  fireEvent.click(await screen.findByRole("button", { name: /Shell.*make/ }))
  return async () => {
    await sendOutput()
    await waitFor(() => expect(document.querySelector(".pi-tool-call-output")?.textContent).toBe(toolOutputOf(threadId, "bash-1")))
  }
}

/** How often the model dropdown and the composer render while `step` streams `STREAMED_FRAMES` frames. */
async function barAndComposerRenders(step: StreamStep) {
  await step()
  await step()
  const watched = ["ModelDropdown", "PiComposer"] as const
  const before = Object.fromEntries(watched.map((key) => [key, renders.get(key) ?? 0]))
  for (let index = 0; index < STREAMED_FRAMES; index++) await step()
  return Object.fromEntries(watched.map((key) => [key, (renders.get(key) ?? 0) - before[key]]))
}

function settledTurnRenders(): Record<string, number> {
  return Object.fromEntries([...renders].filter(([text]) => /^(Prompt|Answer) \d+$/.test(text)))
}

describe("a thread view a switch of tabs brings to the front", () => {
  beforeAll(installFakeThreadBackend)
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    renders.clear()
  })

  /** A thread view of a loaded session in a tab, whose header and composer renders are counted. */
  async function loadedThreadView(threadId: string) {
    const items = [userItem("u0", "t0", "Prompt 0"), assistantItem("a0", "t0", "Answer 0"), userItem("u1", "t1", "Prompt 1"), assistantItem("a1", "t1", "Answer 1")]
    backend.threads.set(threadId, { summary: threadSummary(threadId), items })
    const { tab, isActive: _isActive, ...actions } = fakeTabContext()
    // One element, as the tab manager hands every tab the same content
    const threadView = <ThreadView threadId={threadId} cwd="/w/repo" layout="tab" renderHeader={() => { count("header"); return null }} />
    const tabWhile = (isActive: boolean) => <TabProvider tab={tab} isActive={isActive} actions={actions}>{threadView}</TabProvider>
    const { rerender } = render(tabWhile(true))
    socket()
    await screen.findByText("Answer 1")
    return (isActive: boolean) => rerender(tabWhile(isActive))
  }

  it("renders neither its header nor its composer again for typed keys", async () => {
    await loadedThreadView("t-typed")
    const typeAndDraw = async (text: string) => {
      typeBurst(composerEditor(), text)
      await act(() => new Promise((resolve) => requestAnimationFrame(resolve)))
    }
    // The first key asks for the command list, which renders the view once
    await typeAndDraw("a")
    await waitFor(() => expect(bodiesOf("GET", "/threads/t-typed/commands")).toHaveLength(1))
    await act(async () => {})

    const watchedRenders = () => [renders.get("header"), renders.get("PiComposer")]
    const rendersBefore = watchedRenders()
    await typeAndDraw(" few more keys")
    expect(watchedRenders()).toEqual(rendersBefore)
  })

  it("renders neither its header, the turns of its loaded session nor its composer again", async () => {
    const setActive = await loadedThreadView("t-switch")
    setActive(false)
    await act(async () => {})

    const rendersInBackground = new Map(renders)
    setActive(true)
    expect(renders).toEqual(rendersInBackground)
    expect([...renders.keys()]).toEqual(expect.arrayContaining(["header", "Answer 1", "PiComposer", "inside PiComposer"]))
  })
})

describe("a Pi tab while its answer streams", () => {
  beforeAll(() => {
    installFakeThreadBackend()
    backend.harnesses = [PI_HARNESS]
  })
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    renders.clear()
    document.body.replaceChildren()
  })

  it.each([
    { frame: "delta", startStream: deltaStream },
    { frame: "tool-output", startStream: toolOutputStream },
  ])("renders neither the top bar nor the composer per $frame frame", async ({ frame, startStream }) => {
    const threadId = `t-chrome-${frame}`
    const { thread } = await streamingTab(threadId)
    expect(await barAndComposerRenders(startStream(thread, threadId))).toEqual({ ModelDropdown: 0, PiComposer: 0 })
  })

  it("renders no turn per delta in a hidden tab, and the current transcript once shown", async () => {
    const { thread, setActive } = await streamingTab("t-hidden")
    let answer = ""
    const streamDelta = async () => {
      answer += "b"
      thread.emit("t-hidden", { type: "item.updated", item: assistantItem("a-live", "t-live", answer) })
      await waitFor(() => expect(JSON.stringify(liveThread("t-hidden").store.get().thread.transcript)).toContain(`"${answer}"`))
      await act(async () => {})
    }
    await streamDelta()
    expect(renders.get(answer)).toBeGreaterThan(0)

    setActive(false)
    const rendersWhenHidden = new Map(renders)
    for (let index = 0; index < STREAMED_FRAMES; index++) await streamDelta()
    expect(renders).toEqual(rendersWhenHidden)

    setActive(true)
    expect(renders.get(answer)).toBeGreaterThan(0)
  })

  it.each([
    { frame: "delta", startStream: deltaStream },
    { frame: "tool-output", startStream: shownToolOutputStream },
  ])("renders no settled turn per $frame frame, open or collapsed", async ({ frame, startStream }) => {
    const threadId = `t-settled-${frame}`
    const { thread } = await streamingTab(threadId)
    fireEvent.click(screen.getByRole("button", { name: "Prompt 2" }))
    const step = await startStream(thread, threadId)
    const before = settledTurnRenders()
    for (let index = 0; index < STREAMED_FRAMES; index++) await step()
    expect(settledTurnRenders()).toEqual(before)
  })
})

describe("a transcript's settled turns", () => {
  const AT = "2026-01-01T00:00:00Z"
  const fileLinks = { base: "/w/repo", open: noop }
  const turnActions = { onRemoveFrom: noop, onEdit: noop }
  const prompt = (index: number): ThreadItem => ({ kind: "user", itemId: `u${index}`, turnId: `turn-${index}`, text: `Prompt ${index}`, images: [], contextLabels: [] })
  const answer = (index: number): ThreadItem => ({ kind: "assistant", itemId: `a${index}`, text: `Answer ${index}` })
  const readCall: ThreadItem = { kind: "toolCall", itemId: "call-1", callId: "c1", toolName: "read", args: { path: "notes.md" } }
  const readResult = { content: "notes", isError: false, images: [] }
  const uiPart = (content: string): ThreadItem => ({ kind: "uiPart", itemId: "ui-part:0", callId: "part-0", tool: "unknown-tool", at: AT, content })

  const view = (transcript: Partial<Transcript>) => (
    <ThreadTranscript transcript={{ items: [], streaming: null, status: "idle", dialog: null, ...transcript }} fileLinks={fileLinks} turnActions={turnActions} />
  )
  const turnElement = (key: string) => document.querySelector<HTMLElement>(`[data-turn-key="${key}"]`)
  const hasAction = (key: string, name: string) => within(turnElement(key)!).queryByRole("button", { name }) !== null
  const hasGoBackAndEdit = (key: string) => [hasAction(key, "Go back to this point"), hasAction(key, "Edit message")]
  const openTurn = (label: string) => fireEvent.click(screen.getByRole("button", { name: label }))

  const firstTurn = [prompt(0), readCall, uiPart("old part"), answer(0)]
  const secondTurn = [prompt(1), answer(1)]
  it.each<{ change: string; items: ThreadItem[]; isApplied: () => boolean }>([
    {
      change: "a late tool result",
      items: [prompt(0), { ...readCall, result: readResult }, uiPart("old part"), answer(0), ...secondTurn],
      isApplied: () => within(turnElement("u0")!).queryByRole("button", { name: /done Read/ }) !== null,
    },
    {
      change: "a UI part's new content",
      items: [prompt(0), readCall, uiPart("new part"), answer(0), ...secondTurn],
      isApplied: () => screen.queryByText("new part") !== null,
    },
    {
      change: "an added item",
      items: [...firstTurn, { kind: "notice", itemId: "n0", level: "info", text: "late notice" }, ...secondTurn],
      isApplied: () => within(turnElement("u0")!).queryByText("late notice") !== null,
    },
    {
      change: "a removed item",
      items: [prompt(0), readCall, answer(0), ...secondTurn],
      isApplied: () => screen.queryByText("old part") === null,
    },
    {
      change: "a prune of its call in a later turn",
      items: [...firstTurn, ...secondTurn, { kind: "contextPruned", itemId: "prune-1", callIds: ["c1"], summary: "Kept fact", freedTokens: 1200 }],
      isApplied: () => screen.queryByRole("button", { name: /\bRead\b/ }) === null,
    },
    {
      change: "a fold over it",
      items: [...firstTurn, ...secondTurn, { kind: "contextFolded", itemId: "fold-1", fromItemId: "u0", toItemId: "a0", summary: "Start", freedTokens: null, title: "Start" }],
      isApplied: () => turnElement("u0") === null,
    },
  ])("show $change", ({ items, isApplied }) => {
    const { rerender } = render(view({ items: [...firstTurn, ...secondTurn] }))
    openTurn("Prompt 0")
    expect(isApplied()).toBe(false)

    rerender(view({ items }))
    expect(isApplied()).toBe(true)
  })

  it("offer edit once their run ended, and the way back while a turn follows", () => {
    const settled = [prompt(0), answer(0), prompt(1)]
    const { rerender } = render(view({ items: settled, streaming: answer(1), status: "running" }))
    openTurn("Prompt 0")
    expect(hasGoBackAndEdit("u0")).toEqual([true, true])
    expect(hasGoBackAndEdit("u1")).toEqual([false, false])

    const ended = [...settled, answer(1)]
    rerender(view({ items: ended, status: "running" }))
    expect(hasGoBackAndEdit("u1")).toEqual([false, false])

    rerender(view({ items: ended }))
    expect(hasGoBackAndEdit("u1")).toEqual([false, true])
  })

  it("stay settled and keep their keys when a new prompt runs, whose turns an edit then counts", () => {
    const items: ThreadItem[] = [{ kind: "notice", itemId: "n0", level: "info", text: "Welcome" }, prompt(0), answer(0), prompt(1), answer(1)]
    const { rerender } = render(view({ items }))
    openTurn("Prompt 0")

    rerender(view({ items: [...items, prompt(2)], status: "running" }))
    const turnKeys = [...document.querySelectorAll("[data-turn-key]")].map((turn) => turn.getAttribute("data-turn-key"))
    expect(turnKeys).toEqual(["before-n0", "u0", "u1", "u2"])
    expect(hasGoBackAndEdit("u0")).toEqual([true, true])
    expect(hasAction("u2", "Edit message")).toBe(false)

    fireEvent.click(within(turnElement("u0")!).getByRole("button", { name: "Edit message" }))
    const editor = screen.getByRole("textbox", { name: "Edit question" })
    fireEvent.change(editor, { target: { value: "Prompt 0, edited" } })
    fireEvent.keyDown(editor, { key: "Enter" })
    expect(screen.getByText("The edit also removes the 2 later turns.")).toBeTruthy()
  })
})
