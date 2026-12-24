// What a transcript change renders in a Pi tab.
// - On a thread (faked backend, `fakeThreadBackend`) a streamed frame renders neither the top bar, the composer nor a settled turn
// - In the bare `ThreadTranscript` a settled turn still follows every change that concerns it
// - Text is counted where it renders (`LaTeXMarkdown`)
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { Profiler, type ComponentProps } from "react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { Harness, TranscriptItem } from "@/lib/domain/threads"
import { liveThread, type ThreadItem, type Transcript } from "@/lib/client"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { PiTab } from "../PiTab"
import { ThreadTranscript } from "../ThreadTranscript"
import { assistantItem, backend, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

const { renders, durations, stable } = vi.hoisted(() => ({
  renders: new Map<string, number>(),
  /** Summed `actualDuration` per `<Profiler>` id, while `durations.measuring` */
  durations: { measuring: false, ms: new Map<string, number>() },
  // Stable identities, like the real providers'
  stable: {
    enabledTools: { enabledTools: [], toggleTool: () => {} },
    settings: { ocrModel: "" },
    neovim: { available: false, enabled: false, setPreferred: () => {} },
  },
}))
const count = vi.hoisted(() => (key: string) => { renders.set(key, (renders.get(key) ?? 0) + 1) })
const profile = vi.hoisted(() => (id: string, _phase: string, actualDuration: number) => {
  if (durations.measuring) durations.ms.set(id, (durations.ms.get(id) ?? 0) + actualDuration)
})
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content }: { content: string }) => {
    count(content)
    return <div>{content}</div>
  },
}))

// A Pi tab on a live thread: the network and socket faked (`installFakeThreadBackend`), the app-wide providers stubbed
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  useResourceOnMount: (await importOriginal<typeof import("@/hooks/useResource")>()).useResourceOnMount,
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
}))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => stable.enabledTools }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => stable.settings,
  useNeovimSetting: () => stable.neovim,
}))
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => () => {}, useRevealPanelTab: () => () => {} }))

// The top bar and the composer, counted and profiled around the real components. Pi's top bar renders into the bar's slots through portals
vi.mock("../PiTopBar", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../PiTopBar")>()
  const { Profiler } = await import("react")
  return { ...actual, PiTopBar: (props: ComponentProps<typeof actual.PiTopBar>) => <Profiler id="bar" onRender={profile}><actual.PiTopBar {...props} /></Profiler> }
})
vi.mock("@/features/settings/ModelDropdown", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/features/settings/ModelDropdown")>()
  return { ...actual, ModelDropdown: (props: ComponentProps<typeof actual.ModelDropdown>) => { count("ModelDropdown"); return <actual.ModelDropdown {...props} /> } }
})
vi.mock("../PiComposer", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../PiComposer")>()
  const { Profiler } = await import("react")
  return {
    ...actual,
    PiComposer: (props: ComponentProps<typeof actual.PiComposer>) => {
      count("PiComposer")
      return <Profiler id="composer" onRender={profile}><actual.PiComposer {...props} /></Profiler>
    },
  }
})

beforeAll(() => { Element.prototype.scrollIntoView = () => {} })
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
// The composer keeps its draft there, jsdom under this Node has none
const stored = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => { stored.set(key, value) },
  removeItem: (key: string) => { stored.delete(key) },
})

const noop = () => {}

/** Socket frames each test streams. A part that renders per frame shows after one; the others tell a stray render from a steady one. */
const STREAMED_FRAMES = 10
const SETTLED_TURNS = 5

const PI: Harness = {
  id: "pi-bare", label: "Pi", capabilities: [], available: true,
  models: [{ id: "anthropic/claude", label: "Claude", contextWindow: 200000, thinkingLevels: ["off", "medium", "high"] }],
}

const modelProps = {
  models: { ollama: [], providers: [], defaults: { small_model: "", vision_model: "" }, tab_order: [], unavailable: [] },
  onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" as const,
}

const tabValue: TabContextValue = {
  tab: { id: "tab-1", chatId: "c1", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG, projectSlug: null, workspaceItem: null, itemHidden: false },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

/** A Pi tab with its top bar slots on running thread `threadId` of `SETTLED_TURNS` settled turns and a live prompt: answers the thread's socket. */
async function streamingTab(threadId: string) {
  const settledItems = Array.from({ length: SETTLED_TURNS }, (_, index): TranscriptItem[] => [
    userItem(`u${index}`, `t${index}`, `Prompt ${index}`),
    assistantItem(`a${index}`, `t${index}`, `Answer ${index}`),
  ]).flat()
  const items = [...settledItems, userItem("u-live", "t-live", "Prompt live")]
  backend.threads.set(threadId, { summary: threadSummary(threadId, { status: "running" }), items })
  const topBar = document.body.appendChild(document.createElement("div"))
  const slots = { thinking: topBar.appendChild(document.createElement("div")), model: topBar.appendChild(document.createElement("div")), usage: topBar.appendChild(document.createElement("div")), brainstorm: null }
  const tabWhile = (isActive: boolean) => (
    <TabContext.Provider value={{ ...tabValue, isActive }}>
      <Profiler id="tab" onRender={profile}>
        <PiTab view={{ repo: "/w/repo", threadId }} onViewChange={noop} modelProps={modelProps} slots={slots} />
      </Profiler>
    </TabContext.Provider>
  )
  const { rerender } = render(tabWhile(true))
  const threadSocket = socket()
  await waitFor(() => expect(renders.get(`Answer ${SETTLED_TURNS - 1}`)).toBeGreaterThan(0))
  await waitFor(() => expect(renders.get("ModelDropdown")).toBeGreaterThan(0))
  return { thread: threadSocket, setActive: (isActive: boolean) => rerender(tabWhile(isActive)) }
}

/** The output the live thread holds for tool call `callId`. */
function toolOutputOf(threadId: string, callId: string): string | undefined {
  const { items } = liveThread(threadId).store.get().thread.transcript
  const call = items.find((item) => item.kind === "toolCall" && item.callId === callId)
  return call?.kind === "toolCall" ? call.result?.content : undefined
}

/** Renders of the top bar's model dropdown and of the composer while `step` runs `STREAMED_FRAMES` times (one socket frame each), logged with their share of render time. */
async function barAndComposerRenders(label: string, step: () => Promise<void>) {
  await step()
  await step()
  const watched = ["ModelDropdown", "PiComposer"] as const
  const before = Object.fromEntries(watched.map((key) => [key, renders.get(key) ?? 0]))
  durations.ms.clear()
  durations.measuring = true
  for (let index = 0; index < STREAMED_FRAMES; index++) await step()
  durations.measuring = false
  const counts = Object.fromEntries(watched.map((key) => [key, (renders.get(key) ?? 0) - before[key]]))
  const { bar = 0, composer = 0, tab: total = 0 } = Object.fromEntries(durations.ms)
  console.info(`pi, ${STREAMED_FRAMES} ${label} frames: ${JSON.stringify(counts)}; bar ${(100 * bar / total).toFixed(1)}%, composer ${(100 * composer / total).toFixed(1)}% of ${total.toFixed(0)} ms`)
  return counts
}

/** Renders so far of the settled turns' texts, by text. */
function settledTurnRenders(): Record<string, number> {
  return Object.fromEntries([...renders].filter(([text]) => /^(Prompt|Answer) \d+$/.test(text)))
}

describe("a Pi tab while its answer streams", () => {
  beforeAll(() => {
    installFakeThreadBackend()
    backend.harnesses = [PI]
  })
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    renders.clear()
    document.body.replaceChildren()
  })

  it("renders neither the top bar nor the composer per delta frame (measure)", async () => {
    const { thread } = await streamingTab("t-delta")
    let answer = ""
    const counts = await barAndComposerRenders("delta", async () => {
      answer += "b"
      thread.emit("t-delta", { type: "item.updated", item: assistantItem("a-live", "t-live", answer) })
      await waitFor(() => expect(renders.get(answer)).toBeGreaterThan(0))
    })
    // The view reads its chrome through selectors: a text frame renders the transcript only
    expect(counts).toEqual({ ModelDropdown: 0, PiComposer: 0 })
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

  it("renders neither the top bar nor the composer per tool-output frame (measure)", async () => {
    const { thread } = await streamingTab("t-tool")
    thread.emit("t-tool", { type: "item.added", item: { id: "bash-1", turn: "t-live", at: "", type: "tool_call", callId: "bash-1", name: "bash", input: { command: "make" } } })
    let line = 0
    const counts = await barAndComposerRenders("tool-output", async () => {
      const output = `line ${++line}`
      thread.emit("t-tool", { type: "item.updated", item: { id: "bash-1:result", turn: "t-live", at: "", type: "tool_result", callId: "bash-1", output, isError: false } })
      await waitFor(() => expect(toolOutputOf("t-tool", "bash-1")).toBe(output))
      await act(async () => {})
    })
    expect(counts).toEqual({ ModelDropdown: 0, PiComposer: 0 })
  })

  it("renders no settled turn per delta frame, open or collapsed", async () => {
    const { thread } = await streamingTab("t-settled-delta")
    fireEvent.click(screen.getByRole("button", { name: "Prompt 2" }))
    const before = settledTurnRenders()
    let answer = ""
    for (let frame = 0; frame < STREAMED_FRAMES; frame++) {
      answer += "b"
      thread.emit("t-settled-delta", { type: "item.updated", item: assistantItem("a-live", "t-live", answer) })
      await waitFor(() => expect(renders.get(answer)).toBeGreaterThan(0))
    }
    expect(settledTurnRenders()).toEqual(before)
  })

  it("renders no settled turn per tool-output frame, open or collapsed", async () => {
    const { thread } = await streamingTab("t-settled-tool")
    fireEvent.click(screen.getByRole("button", { name: "Prompt 2" }))
    thread.emit("t-settled-tool", { type: "item.added", item: { id: "bash-1", turn: "t-live", at: "", type: "tool_call", callId: "bash-1", name: "bash", input: { command: "make" } } })
    fireEvent.click(await screen.findByRole("button", { name: /Shell.*make/ }))
    const before = settledTurnRenders()
    for (let frame = 0; frame < STREAMED_FRAMES; frame++) {
      const output = `output ${frame}`
      thread.emit("t-settled-tool", { type: "item.updated", item: { id: "bash-1:result", turn: "t-live", at: "", type: "tool_result", callId: "bash-1", output, isError: false } })
      await waitFor(() => expect(document.querySelector(".pi-tool-call-output")?.textContent).toBe(output))
    }
    expect(settledTurnRenders()).toEqual(before)
  })
})

describe("a transcript's settled turns", () => {
  const AT = "2026-01-01T00:00:00Z"
  const fileLinks = { base: "/w/repo", open: noop }
  const turnActions = { onFork: noop, onEdit: noop }
  const prompt = (index: number): ThreadItem => ({ kind: "user", itemId: `u${index}`, text: `Prompt ${index}`, images: [], contextLabels: [] })
  const answer = (index: number, checkpointId?: string): ThreadItem => ({ kind: "assistant", itemId: `a${index}`, text: `Answer ${index}`, checkpointId })
  const readCall: ThreadItem = { kind: "toolCall", itemId: "call-1", callId: "c1", toolName: "read", args: { path: "notes.md" } }
  const readResult = { content: "notes", isError: false, images: [] }
  const uiPart = (content: string): ThreadItem => ({ kind: "uiPart", itemId: "ui-part:0", tool: "unknown-tool", toolCallId: null, at: AT, content })

  const view = (transcript: Partial<Transcript>) => (
    <ThreadTranscript transcript={{ items: [], streaming: null, status: "idle", dialog: null, ...transcript }} fileLinks={fileLinks} turnActions={turnActions} />
  )
  const turnElement = (key: string) => document.querySelector<HTMLElement>(`[data-turn-key="${key}"]`)
  const hasAction = (key: string, name: string) => within(turnElement(key)!).queryByRole("button", { name }) !== null
  const hasForkAndEdit = (key: string) => [hasAction(key, "Branch session from this point"), hasAction(key, "Edit message")]
  const openTurn = (label: string) => fireEvent.click(screen.getByRole("button", { name: label }))

  afterEach(cleanup)

  const firstTurn = [prompt(0), readCall, uiPart("old part"), answer(0)]
  const secondTurn = [prompt(1), answer(1)]
  it.each<{ change: string; items: ThreadItem[]; isApplied: () => boolean }>([
    {
      change: "a checkpoint, by its fork action",
      items: [prompt(0), readCall, uiPart("old part"), answer(0, "checkpoint-0"), ...secondTurn],
      isApplied: () => hasAction("u0", "Branch session from this point"),
    },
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

  it("offer fork and edit, the last turn once its run ended", () => {
    const settled = [prompt(0), answer(0, "checkpoint-0"), prompt(1)]
    const { rerender } = render(view({ items: settled, streaming: answer(1), status: "running" }))
    openTurn("Prompt 0")
    expect(hasForkAndEdit("u0")).toEqual([true, true])
    expect(hasForkAndEdit("u1")).toEqual([false, false])

    const ended = [...settled, answer(1, "checkpoint-1")]
    rerender(view({ items: ended, status: "running" }))
    expect(hasForkAndEdit("u1")).toEqual([false, false])

    rerender(view({ items: ended }))
    expect(hasForkAndEdit("u1")).toEqual([true, true])
  })

  it("stay settled and keep their keys when a new prompt runs, whose turns an edit then counts", () => {
    const items: ThreadItem[] = [{ kind: "notice", itemId: "n0", level: "info", text: "Welcome" }, prompt(0), answer(0, "checkpoint-0"), prompt(1), answer(1, "checkpoint-1")]
    const { rerender } = render(view({ items }))
    openTurn("Prompt 0")

    rerender(view({ items: [...items, prompt(2)], status: "running" }))
    const turnKeys = [...document.querySelectorAll("[data-turn-key]")].map((turn) => turn.getAttribute("data-turn-key"))
    expect(turnKeys).toEqual(["before-n0", "u0", "u1", "u2"])
    expect(hasForkAndEdit("u0")).toEqual([true, true])
    expect(hasAction("u2", "Edit message")).toBe(false)

    fireEvent.click(within(turnElement("u0")!).getByRole("button", { name: "Edit message" }))
    const editor = screen.getByRole("textbox", { name: "Edit question" })
    fireEvent.change(editor, { target: { value: "Prompt 0, edited" } })
    fireEvent.keyDown(editor, { key: "Enter" })
    expect(screen.getByText("The edit also removes the 2 later turns.")).toBeTruthy()
  })
})
