// Tests of the Pi tab on agent threads: the new-thread launcher over the harness catalog, a chat's launch, a thread's composer and
// readouts, the thread parts it plugs into `ThreadView`, and a tab still naming a pre-thread Pi session. The backend's thread routes
// and socket are faked (`fakeThreadBackend`), factory calls per test through `answerRoutes`; `ThreadView` is the real one, spied.
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest"
import { useState } from "react"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { composerEditor, draftText, pressKey, sendText as sendComposerText, typeInto } from "@/components/ui/__tests__/composerDriver"
import type { Harness, ThreadDefaults } from "@/lib/domain/threads"
import { setUserSetting } from "@/lib/settings/userSettings"
import type { Attachment, ModelsResponse, PiView } from "@/lib/domain/types"
import { keepLocalFile, resetResources } from "@/lib/client"
import { PiTab, useLaunchHarness, type PiLaunch } from "../PiTab"
import { ThreadView, type ThreadViewProps } from "../ThreadView"
import { THREAD_DEFAULTS, backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, socket, threadSummary, userItem } from "./fakeThreadBackend"

vi.mock("../ThreadView", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../ThreadView")>()
  return { ...actual, ThreadView: vi.fn(actual.ThreadView) }
})

vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/editor/FilePanel", () => ({ useOpenFile: () => () => {}, useRevealPanelTab: () => () => {} }))

const PI: Harness = {
  id: "pi-bare", label: "Pi", capabilities: ["checkpoints"], available: true,
  models: [
    { id: "anthropic/claude-haiku-4-5", label: "Claude Haiku 4.5", contextWindow: 200000, thinkingLevels: ["off", "minimal", "low", "medium", "high"] },
    { id: "openrouter/acme/model-x", label: "acme/model-x", contextWindow: 128000, thinkingLevels: [] },
  ],
}
const CODEX: Harness = { id: "codex-bare", label: "Codex", capabilities: [], available: true, models: [{ id: "gpt-5", label: "GPT-5", contextWindow: null, thinkingLevels: ["low", "medium", "high"] }] }

// The user's catalog: a Pi row pick, a model typed under OpenRouter, and one the gateway does not serve
const MODELS: ModelsResponse = {
  ollama: [],
  providers: [
    { label: "Pi", provider_id: "litellm_proxy", models: ["anthropic/claude-haiku-4-5"], source: "pi" },
    { label: "OpenRouter", provider_id: "openrouter", models: ["acme/model-x", "acme/gone"] },
  ],
  defaults: { small_model: "", vision_model: "" },
  tab_order: ["Pi", "OpenRouter"],
  unavailable: ["openrouter/acme/gone"],
}
const MODEL_PROPS = { models: MODELS, onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" as const }
const NEW_VIEW = { repo: "/w/repo", threadId: null }

function sendText(text: string) {
  sendComposerText(composerEditor(), text)
}

/** A top bar with the slots a Pi tab fills, attached to the document. */
function topBarSlots() {
  const topBar = document.body.appendChild(document.createElement("div"))
  const slot = () => topBar.appendChild(document.createElement("div"))
  return { thinking: slot(), model: slot(), usage: slot(), brainstorm: null }
}

/** An uploaded image, readable from the page's own copy, and the block the backend gets for it. */
function uploadedImage(): { attachment: Attachment; sent: { mimeType: string; data: string } } {
  const attachment = { name: "img-01.png", mime: "image/png", url: "/api/files/chat/c1/att/img-01.png", active: true }
  keepLocalFile(attachment.url, new File(["frog"], attachment.name, { type: attachment.mime }))
  return { attachment, sent: { mimeType: "image/png", data: btoa("frog") } }
}

/** A tab that follows its own view changes and drops a launch once it is settled, as the app's tab does. */
function OwnedPiTab({ firstLaunch }: { firstLaunch: PiLaunch }) {
  const [view, setView] = useState<PiView>(NEW_VIEW)
  const [launch, setLaunch] = useState<PiLaunch | null>(firstLaunch)
  return <PiTab view={view} onViewChange={setView} modelProps={MODEL_PROPS} launch={launch} onLaunched={() => setLaunch(null)} />
}

/** The props the tab last rendered `ThreadView` with. */
function threadViewProps(): ThreadViewProps {
  return vi.mocked(ThreadView).mock.lastCall![0]
}

type Route = (path: string, body: unknown) => Response | null

/** Answer the requests `route` answers (non-null), every other one through the fake thread backend. */
function answerRoutes(route: Route) {
  const threadBackend = vi.mocked(fetch).getMockImplementation()!
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    const path = new URL(String(input)).pathname.replace(/^.*\/api/, "")
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : null
    return route(path, body) ?? threadBackend(input, init)
  })
}

let threadBackendFetch: typeof fetch
beforeAll(() => {
  installFakeThreadBackend()
  threadBackendFetch = vi.mocked(fetch).getMockImplementation()!
})

describe("PiTab", () => {
  let stored: Map<string, string>
  beforeEach(() => {
    stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
    backend.harnesses = [PI, CODEX]
  })
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    vi.mocked(fetch).mockImplementation(threadBackendFetch)
    document.body.replaceChildren()
  })

  it("shows the backend's default, starts a thread without a model, then sends the first message to it", async () => {
    const onViewChange = vi.fn()
    const { rerender } = render(<PiTab view={NEW_VIEW} onViewChange={onViewChange} modelProps={MODEL_PROPS} slots={topBarSlots()} />)
    expect(await screen.findByRole("button", { name: "Reasoning: low" })).toBeInTheDocument()
    expect(bodiesOf("GET", "/threads/defaults")).toHaveLength(1)
    sendText("hello")

    await waitFor(() => expect(onViewChange).toHaveBeenCalledWith({ repo: "/w/repo", threadId: "t-new" }))
    expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo" }])
    rerender(<PiTab view={{ repo: "/w/repo", threadId: "t-new" }} onViewChange={onViewChange} modelProps={MODEL_PROPS} />)
    socket()
    await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toEqual([{ text: "hello", images: [], mode: "prompt" }]))
  })

  it("starts on the checkout's branch, or on another one picked beside the repository", async () => {
    answerRoutes((path) => (path === "/threads/branches" ? Response.json({ current: "work", branches: ["main", "work"] }) : null))
    const start = async (pick: string | null) => {
      const view = render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} slots={topBarSlots()} />)
      const selector = await screen.findByRole("button", { name: "Branch: work" })
      if (pick) {
        fireEvent.click(selector)
        fireEvent.click(await screen.findByText(pick))
      }
      sendText("hello")
      await waitFor(() => expect(bodiesOf("POST", "/threads").length).toBeGreaterThan(0))
      view.unmount()
    }
    await start(null)
    expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", branch: "work" }])
    resetFakeThreadBackend()
    backend.harnesses = [PI, CODEX]
    await start("main")
    expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", branch: "main" }])
  })

  it.each([
    { place: "role", posted: [{ cwd: "/w/repo", model: { harness: "pi-bare", model: "openrouter/acme/model-x", thinking: null } }] },
    { place: "project", posted: [{ cwd: "/w/repo" }] },
  ])("starts on the last used model only over a default from the $place layer", async ({ place, posted }) => {
    setUserSetting("last_model", "openrouter/acme/model-x")
    answerRoutes((path) => (path === "/settings" ? Response.json({ last_model: "openrouter/acme/model-x" }) : null))
    const before = THREAD_DEFAULTS.modelPlace
    THREAD_DEFAULTS.modelPlace = place as ThreadDefaults["modelPlace"]
    onTestFinished(() => { THREAD_DEFAULTS.modelPlace = before })
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} slots={topBarSlots()} />)
    await waitFor(() => expect(bodiesOf("GET", "/threads/defaults")).toHaveLength(1))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual(posted))
  })

  it("starts on the catalog model and thinking level picked in the empty tab's top bar", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} slots={topBarSlots()} />)

    fireEvent.click(await screen.findByRole("button", { name: "Reasoning: low" }))
    fireEvent.click(screen.getByRole("menuitemradio", { name: "high" }))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "high" } }]))
  })

  it("offers only the catalog models the harness serves and starts on a typed OpenRouter model", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} slots={topBarSlots()} />)

    fireEvent.click(await screen.findByRole("button", { name: /^Model: / }))
    fireEvent.click(screen.getByRole("button", { name: "OpenRouter" }))
    expect(screen.queryByRole("menuitemradio", { name: "acme/gone" })).toBeNull()
    fireEvent.click(screen.getByRole("menuitemradio", { name: "acme/model-x" }))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "pi-bare", model: "openrouter/acme/model-x", thinking: null } }]))
  })

  it("starts on another harness picked in the model dropdown, on its first model", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} slots={topBarSlots()} />)

    fireEvent.click(await screen.findByRole("button", { name: /^Model: / }))
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    fireEvent.click(screen.getByRole("radio", { name: "Codex" }))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "codex-bare", model: "gpt-5", thinking: "low" } }]))
  })

  it("keeps an empty tab's draft per repo", () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    typeInto(composerEditor(), "half a thought")
    expect(stored.get("gigachad:draft:pi:new:/w/repo")).toBe("half a thought")
  })

  it("uploads an empty tab's image under a conversation without slashes, which the backend refuses", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    const image = new File(["frog"], "frog.png", { type: "image/png" })
    fireEvent.paste(composerEditor(), { clipboardData: { files: [image], items: [{ type: image.type, getAsFile: () => image }], getData: () => "" } })

    const uploadUrl = () => vi.mocked(fetch).mock.calls.map(([input]) => new URL(String(input))).findLast(({ pathname }) => pathname.endsWith("/files/upload"))
    await waitFor(() => expect(uploadUrl()?.searchParams.get("chat_id")).toBe("pi:new:-w-repo"))
  })

  it("shows a chat's launch as a prompt card while its thread starts on the chat's model", async () => {
    backend.create = () => new Promise(() => {})
    render(<PiTab
      view={NEW_VIEW}
      onViewChange={vi.fn()}
      modelProps={MODEL_PROPS}
      launch={{ text: "hi there", attachments: [], model: "openrouter/acme/model-x", thinking: "high" }}
    />)
    expect(await screen.findByText("hi there")).toBeInTheDocument()
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "pi-bare", model: "openrouter/acme/model-x", thinking: null } }]))
  })

  it("starts a chat's launch on the harness and model picked in the chat", async () => {
    render(<PiTab
      view={NEW_VIEW}
      onViewChange={vi.fn()}
      modelProps={MODEL_PROPS}
      launch={{ text: "hi there", attachments: [], model: "openrouter/acme/model-x", modelRef: { harness: "codex-bare", model: "gpt-5", thinking: "high" } }}
    />)
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "codex-bare", model: "gpt-5", thinking: "high" } }]))
  })

  it("offers an empty chat Pi on the chat's own model, and another harness with its own models", async () => {
    const { result } = renderHook(() => useLaunchHarness())
    await waitFor(() => expect(result.current.choice?.harnesses.map((harness) => harness.id)).toEqual(["pi-bare", "codex-bare"]))
    expect(result.current.choice?.harness).toBe("pi-bare")
    expect(result.current.modelRef).toBeNull()
    expect(result.current.controls).toBeNull()

    act(() => result.current.choice!.onHarness("codex-bare"))
    expect(result.current.modelRef).toEqual({ harness: "codex-bare", model: "gpt-5", thinking: "medium" })
    expect(result.current.controls?.models.map((model) => model.id)).toEqual(["gpt-5"])

    act(() => result.current.choice!.onHarness("pi-bare"))
    expect(result.current.modelRef).toBeNull()
  })

  it("keeps the picked harness app-wide: a launcher opened later starts on it", async () => {
    const first = renderHook(() => useLaunchHarness())
    await waitFor(() => expect(first.result.current.choice).not.toBeNull())
    act(() => first.result.current.choice!.onHarness("codex-bare"))
    first.unmount()

    const { result } = renderHook(() => useLaunchHarness())
    await waitFor(() => expect(result.current.choice?.harness).toBe("codex-bare"))
    expect(result.current.modelRef).toEqual({ harness: "codex-bare", model: "gpt-5", thinking: "medium" })
  })

  it("starts a chat's launch without a model on the backend's default when the harness catalog cannot be read", async () => {
    resetResources()
    backend.harnessesError = "Agent engine is down"
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} launch={{ text: "hi there", attachments: [] }} />)

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo" }]))
    resetResources()
  })

  it("shows why a start failed with the composer's notices", async () => {
    backend.create = async () => Response.json({ detail: "/w/repo is not a folder" }, { status: 404 })
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
    sendText("hello")
    expect(await screen.findByText("/w/repo is not a folder")).toHaveClass("text-danger")
  })

  it("puts a launch whose thread cannot be created into the composer, a resend starts on the launch's model", async () => {
    const { attachment, sent } = uploadedImage()
    backend.create = async () => Response.json({ detail: "The engine is down" }, { status: 503 })
    render(<OwnedPiTab firstLaunch={{ text: "what is this", attachments: [attachment], model: "openrouter/acme/model-x", thinking: "high" }} />)

    expect(await screen.findByText("The engine is down")).toHaveClass("text-danger")
    expect(await screen.findByRole("button", { name: "Preview img-01.png" })).toBeInTheDocument()
    expect(draftText(composerEditor())).toBe("what is this")
    expect(screen.queryByRole("button", { name: "what is this" })).toBeNull()

    backend.create = null
    pressKey(composerEditor(), "Enter")
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(2))
    const [launched, resent] = bodiesOf("POST", "/threads")
    expect(launched).toEqual({ cwd: "/w/repo", model: { harness: "pi-bare", model: "openrouter/acme/model-x", thinking: null } })
    expect(resent).toEqual(launched)
    await waitFor(() => expect(threadViewProps().threadId).toBe("t-new"))
    socket()
    await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toEqual([{ text: "what is this", images: [sent], mode: "prompt" }]))
  })

  it("puts a first message whose send failed into the created thread's composer, a resend goes to that thread", async () => {
    const { attachment, sent } = uploadedImage()
    let isSendRefused = true
    answerRoutes((path) => (path === "/threads/t-new/send" && isSendRefused ? Response.json({ detail: "The send failed" }, { status: 500 }) : null))
    render(<OwnedPiTab firstLaunch={{ text: "what is this", attachments: [attachment] }} />)
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(1))
    await waitFor(() => expect(threadViewProps().threadId).toBe("t-new"))
    socket()

    expect(await screen.findByText("The send failed")).toHaveClass("text-danger")
    expect(await screen.findByRole("button", { name: "Preview img-01.png" })).toBeInTheDocument()
    expect(draftText(composerEditor())).toBe("what is this")
    await waitFor(() => expect(threadViewProps().pendingPrompt).toBeNull())

    isSendRefused = false
    pressKey(composerEditor(), "Enter")
    await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toEqual([{ text: "what is this", images: [sent], mode: "prompt" }]))
    expect(bodiesOf("POST", "/threads")).toHaveLength(1)
  })

  it("shows a large paste as a chip above the thread's composer and sends it with the prompt", async () => {
    backend.threads.set("t1", { summary: threadSummary("t1"), items: [] })
    const code = Array.from({ length: 200 }, (_, line) => `const value${line} = ${line}`).join("\n")
    render(<PiTab view={{ repo: "/w/repo", threadId: "t1" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    socket()

    fireEvent.paste(await screen.findByRole("textbox"), { clipboardData: { files: [], items: [], getData: () => code } })
    expect(screen.getByRole("button", { name: "Remove pasted text · 200 lines" })).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole("textbox")).not.toHaveAttribute("aria-disabled", "true"))
    sendText("review this")
    await waitFor(() => expect(bodiesOf("POST", "/threads/t1/send")).toEqual([{ text: `review this\n\n${code}`, images: [], mode: "prompt" }]))
  })

  it("steers a running thread and runs a listed command as the harness's", async () => {
    backend.threads.set("t2", { summary: threadSummary("t2", { status: "running" }), items: [] })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t2" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    socket()
    await waitFor(() => expect(bodiesOf("GET", "/threads/t2/items")).toHaveLength(1))

    sendText("look at the tests too")
    await waitFor(() => expect(bodiesOf("POST", "/threads/t2/send")).toEqual([{ text: "look at the tests too", images: [], mode: "steer" }]))
    sendText("/compact keep the plan")
    await waitFor(() => expect(bodiesOf("POST", "/threads/t2/command")).toEqual([{ name: "compact", args: "keep the plan" }]))
  })

  it("shows the thread's cost and cached share in the composer row", async () => {
    backend.threads.set("t3", {
      summary: threadSummary("t3"),
      items: [],
      usage: { inputTokens: 100, outputTokens: 50, cacheReadTokens: 300, cacheWriteTokens: 0, costUsd: 0.16 },
    })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t3" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    socket()
    expect(await screen.findByText(/^0\.16\$/)).toHaveTextContent("0.16$·75% cached")
  })

  it("reads a pre-thread Pi session that is no thread read-only, opening no thread of its own", async () => {
    const onViewChange = vi.fn()
    render(<PiTab view={{ repo: "repo", sessionId: "s1" }} onViewChange={onViewChange} modelProps={MODEL_PROPS} />)
    expect(screen.getByText("Opening session…")).toBeInTheDocument()
    await waitFor(() => expect(bodiesOf("GET", "/threads/legacy/s1/items")).toHaveLength(1))
    expect(backend.requests.filter((request) => request.method === "POST")).toEqual([])
    expect(onViewChange).not.toHaveBeenCalled()
  })

  it("rewrites a pre-thread tab to the listed thread of its session", async () => {
    backend.threads.set("s1", { summary: threadSummary("s1"), items: [] })
    const onViewChange = vi.fn()
    render(<PiTab view={{ repo: "/w/repo", sessionId: "s1" }} onViewChange={onViewChange} modelProps={MODEL_PROPS} />)
    await waitFor(() => expect(onViewChange).toHaveBeenCalledWith({ repo: "/w/repo", threadId: "s1" }))
  })

  it("passes every thread part to the thread view", async () => {
    backend.threads.set("t4", { summary: threadSummary("t4"), items: [] })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t4" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    socket()
    await waitFor(() => expect(bodiesOf("GET", "/threads/t4/items")).toHaveLength(1))

    const props = threadViewProps()
    expect(props.onShell).toBeTypeOf("function")
    expect(props.onSideQuestion).toBeTypeOf("function")
    expect(props.followUps?.texts).toEqual([])
    expect(props.turnActions?.onFork).toBeTypeOf("function")
    expect(props.turnActions?.onEdit).toBeTypeOf("function")
    expect(props.search?.scrollRef).toBeDefined()
    expect(props.composerRoster).toBeDefined()
    expect(props.aside).toBeDefined()
    // A Pi thread without Pi's context-usage widget has no breakdown yet
    expect(props).toHaveProperty("contextBreakdown", null)
  })

  it("opens a forked turn's thread in the tab's place", async () => {
    backend.threads.set("t4", { summary: threadSummary("t4"), items: [userItem("u1", "turn-1", "hello")] })
    answerRoutes((path) => (path === "/threads/t4/fork" ? Response.json(threadSummary("t-fork")) : null))
    const onViewChange = vi.fn()
    render(<PiTab view={{ repo: "/w/repo", threadId: "t4" }} onViewChange={onViewChange} modelProps={MODEL_PROPS} />)
    socket()
    await waitFor(() => expect(bodiesOf("GET", "/threads/t4/items")).toHaveLength(1))

    await act(() => threadViewProps().turnActions!.onFork!("cp-1"))
    expect(onViewChange).toHaveBeenCalledWith({ repo: "/w/repo", threadId: "t-fork" })
  })

  it("adds what the thread's subagents and factory agents cost in brackets", async () => {
    const subagentResult = { content: [], details: { results: [{ agent: "scout", index: 0, exitCode: 0, usage: { input: 10, output: 5, cost: 0.3 } }] } }
    backend.threads.set("t5", {
      summary: threadSummary("t5"),
      items: [
        userItem("u1", "turn-1", "look around"),
        { id: "call-1", turn: "turn-1", at: "", type: "tool_call", callId: "call-1", name: "subagent", input: {} },
        { id: "call-1:result", turn: "turn-1", at: "", type: "tool_result", callId: "call-1", output: JSON.stringify(subagentResult), isError: false },
      ],
      usage: { inputTokens: 100, outputTokens: 50, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: 0.16 },
    })
    const wavesList = { waveRows: [], activeAgents: [], cost: 1, brainstormRef: null }
    answerRoutes((path, body) => {
      const isWavesListOfThread = path === "/factory/call" && JSON.stringify(body) === JSON.stringify({ action: "waves.list", params: { origin: "t5", parts: ["waveRows", "activeAgents", "cost", "brainstormRef"] } })
      return isWavesListOfThread ? Response.json(wavesList) : null
    })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t5" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    socket()

    expect(await screen.findByText(/^0\.16\$/)).toHaveTextContent("0.16$ (1.30$)")
  })

  it("reads the factory's work under the harness's own session id, beside the thread id", async () => {
    backend.threads.set("t6", { summary: threadSummary("t6", { harnessSessionId: "pi-session-6" }), items: [userItem("u1", "turn-1", "hi")] })
    const origins: string[] = []
    answerRoutes((path, body) => {
      const { action, params } = (body ?? {}) as { action?: string; params?: { origin?: string } }
      if (path !== "/factory/call" || action !== "waves.list") return null
      origins.push(params?.origin ?? "")
      return Response.json({ waveRows: [], activeAgents: [], cost: null, brainstormRef: null })
    })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t6" }} onViewChange={vi.fn()} modelProps={MODEL_PROPS} />)
    socket()

    await waitFor(() => expect(origins).toContain("pi-session-6"))
    expect(origins).toContain("t6")
  })
})
