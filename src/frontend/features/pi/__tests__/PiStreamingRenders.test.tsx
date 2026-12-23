import { act, cleanup, render, waitFor } from "@testing-library/react"
import { Profiler, type ComponentProps } from "react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { Harness, TranscriptItem } from "@/lib/domain/threads"
import { liveThread } from "@/lib/client"
import { PiTab } from "../PiTab"
import { assistantItem, backend, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

/**
 * A Pi tab on a thread (faked backend, `fakeThreadBackend`) renders neither its top bar nor its composer per streamed frame.
 * Text is counted where it renders (`LaTeXMarkdown`).
 */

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

const PI: Harness = {
  id: "pi-bare", label: "Pi", capabilities: [], available: true,
  models: [{ id: "anthropic/claude", label: "Claude", contextWindow: 200000, thinkingLevels: ["off", "medium", "high"] }],
}

const modelProps = {
  models: { ollama: [], providers: [], defaults: { small_model: "", vision_model: "" }, tab_order: [], unavailable: [] },
  onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" as const,
}

/** A Pi tab with its top bar slots on running thread `threadId` of 20 settled turns and a live prompt: answers the thread's socket. */
async function streamingTab(threadId: string) {
  const settledItems = Array.from({ length: 20 }, (_, index): TranscriptItem[] => [
    userItem(`u${index}`, `t${index}`, `Prompt ${index}`),
    assistantItem(`a${index}`, `t${index}`, `Answer ${index}`),
  ]).flat()
  const items = [...settledItems, userItem("u-live", "t-live", "Prompt live")]
  backend.threads.set(threadId, { summary: threadSummary(threadId, { status: "running" }), items })
  const topBar = document.body.appendChild(document.createElement("div"))
  const slots = { thinking: topBar.appendChild(document.createElement("div")), model: topBar.appendChild(document.createElement("div")), usage: topBar.appendChild(document.createElement("div")), brainstorm: null }
  render(
    <Profiler id="tab" onRender={profile}>
      <PiTab view={{ repo: "/w/repo", threadId }} onViewChange={noop} modelProps={modelProps} slots={slots} />
    </Profiler>,
  )
  const threadSocket = socket()
  await waitFor(() => expect(renders.get("Answer 19")).toBeGreaterThan(0))
  await waitFor(() => expect(renders.get("ModelDropdown")).toBeGreaterThan(0))
  return threadSocket
}

/** The output the live thread holds for tool call `callId`. */
function toolOutputOf(threadId: string, callId: string): string | undefined {
  const { items } = liveThread(threadId).store.get().thread.transcript
  const call = items.find((item) => item.kind === "toolCall" && item.callId === callId)
  return call?.kind === "toolCall" ? call.result?.content : undefined
}

/** Renders of the top bar's model dropdown and of the composer while `step` runs 100 times (one socket frame each), logged with their share of render time. */
async function barAndComposerRenders(label: string, step: () => Promise<void>) {
  await step()
  await step()
  const watched = ["ModelDropdown", "PiComposer"] as const
  const before = Object.fromEntries(watched.map((key) => [key, renders.get(key) ?? 0]))
  durations.ms.clear()
  durations.measuring = true
  for (let index = 0; index < 100; index++) await step()
  durations.measuring = false
  const counts = Object.fromEntries(watched.map((key) => [key, (renders.get(key) ?? 0) - before[key]]))
  const { bar = 0, composer = 0, tab: total = 0 } = Object.fromEntries(durations.ms)
  console.info(`pi, 100 ${label} frames: ${JSON.stringify(counts)}; bar ${(100 * bar / total).toFixed(1)}%, composer ${(100 * composer / total).toFixed(1)}% of ${total.toFixed(0)} ms`)
  return counts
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
    const thread = await streamingTab("t-delta")
    let answer = ""
    const counts = await barAndComposerRenders("delta", async () => {
      answer += "b"
      thread.emit("t-delta", { type: "item.updated", item: assistantItem("a-live", "t-live", answer) })
      await waitFor(() => expect(renders.get(answer)).toBeGreaterThan(0))
    })
    // The view reads its chrome through selectors: a text frame renders the transcript only
    expect(counts).toEqual({ ModelDropdown: 0, PiComposer: 0 })
  }, 20_000)

  it("renders neither the top bar nor the composer per tool-output frame (measure)", async () => {
    const thread = await streamingTab("t-tool")
    thread.emit("t-tool", { type: "item.added", item: { id: "bash-1", turn: "t-live", at: "", type: "tool_call", callId: "bash-1", name: "bash", input: { command: "make" } } })
    let line = 0
    const counts = await barAndComposerRenders("tool-output", async () => {
      const output = `line ${++line}`
      thread.emit("t-tool", { type: "item.updated", item: { id: "bash-1:result", turn: "t-live", at: "", type: "tool_result", callId: "bash-1", output, isError: false } })
      await waitFor(() => expect(toolOutputOf("t-tool", "bash-1")).toBe(output))
      await act(async () => {})
    })
    expect(counts).toEqual({ ModelDropdown: 0, PiComposer: 0 })
  // 100 frames through the whole tab: takes about as long as the default limit on a busy machine
  }, 20_000)
})
