// Tests of the Pi tab's three states, with the backend faked and the real `ThreadView`, spied.
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest"
import { useState } from "react"
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { composerEditor, draftText, pressKey, sendText as sendComposerText, typeInto } from "@/components/ui/__tests__/composerDriver"
import type { Harness, ThreadDefaults, TranscriptItem } from "@/lib/domain/threads"
import { loadUserSettings, setUserSetting } from "@/lib/settings/userSettings"
import type { Attachment, ModelsResponse, PiView } from "@/lib/domain/types"
import { keepLocalFile } from "@/lib/client"
import { cancelInteraction, startPageRecording } from "@/lib/perf"
import { cancelAllInteractions } from "@/lib/perf/interactions"
import { openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { frontThread } from "../frontThread"
import { addDraftAttachment } from "@/features/conversation/composer/useDraftAttachments"
import { newThreadSessionKey, piDraftKey } from "../composerInput"
import { PiTab, useLaunchHarness, type CarriedDraft } from "../PiTab"
import { PiWorkspacePicker } from "../PiWorkspacePicker"
import { ThreadView, type ThreadViewProps } from "../ThreadView"
import { THREAD_DEFAULTS, backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, socket } from "@/__tests__/threadBackend"
import { openWorkspace, threadSummary, userItem } from "@/__tests__/threadFixtures"

vi.mock("../ThreadView", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../ThreadView")>()
  return { ...actual, ThreadView: vi.fn(actual.ThreadView) }
})

vi.mock("../PiWorkspacePicker", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../PiWorkspacePicker")>()
  return { ...actual, PiWorkspacePicker: vi.fn(actual.PiWorkspacePicker) }
})

const login = vi.hoisted(() => ({ hasHostAccess: false }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useHostAccess: () => login.hasHostAccess,
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/editor/FilePanel", () => ({
  usePanelTabShown: () => false, usePanelView: () => ({ isShown: false, open: () => {}, close: () => {}, toggle: () => {} }),
  useOpenFile: () => () => {}, useRevealPanelTab: () => () => {},
  PanelLauncher: ({ label }: { label: string }) => <button type="button">{`Panel: ${label}`}</button>,
}))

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
const TAB_PROPS = { modelProps: MODEL_PROPS, onFolder: vi.fn(), onOpenThread: vi.fn() }
const NEW_VIEW = { repo: "/w/repo", threadId: null }

function sendText(text: string) {
  sendComposerText(composerEditor(), text)
}

/** A top bar with the slots a Pi tab fills, attached to the document. */
function topBarSlots() {
  const topBar = document.body.appendChild(document.createElement("div"))
  const slot = () => topBar.appendChild(document.createElement("div"))
  return { thinking: slot(), model: slot(), usage: slot(), brainstorm: null, panels: null }
}

/** Put an uploaded image, readable from the page's own copy, into the new session's draft; answers the block the backend gets for it. */
function attachImageToNewSession(): { mimeType: string; data: string } {
  const attachment: Attachment = { name: "img-01.png", mime: "image/png", url: "/api/files/chat/c1/att/img-01.png", active: true }
  keepLocalFile(attachment.url, new File(["frog"], attachment.name, { type: attachment.mime }))
  addDraftAttachment(piDraftKey(newThreadSessionKey(NEW_VIEW.repo)), attachment)
  return { mimeType: "image/png", data: btoa("frog") }
}

/** A tab that follows its own view changes and drops a carried draft once taken, as the app's tab does. */
function OwnedPiTab({ draft }: { draft: CarriedDraft }) {
  const [view, setView] = useState<PiView>(NEW_VIEW)
  const [carried, setCarried] = useState<CarriedDraft | null>(draft)
  return <PiTab view={view} onViewChange={setView} {...TAB_PROPS} carried={carried} onCarriedTaken={() => setCarried(null)} />
}

function threadViewProps(): ThreadViewProps {
  return vi.mocked(ThreadView).mock.lastCall![0]
}

const requestTo = (path: string) => vi.mocked(fetch).mock.calls.findLast(([url, init]) => String(url).endsWith(path) && init?.method === "POST")?.[1]

/** Let the new session of an `OwnedPiTab` show its first message, then hide the page and answer the interactions it recorded. */
async function recordedFirstMessage() {
  await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(1))
  await waitFor(() => expect(vi.mocked(ThreadView)).toHaveBeenCalled())
  const threadSocket = socket()
  await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toHaveLength(1))
  threadSocket.emit("t-new", { type: "item.added", item: userItem("u1", "turn-1", "hello") })
  await screen.findByText("hello")
  // Painted: the helper records a step in the task after the next frame
  await act(() => new Promise<void>((resolve) => { requestAnimationFrame(() => setTimeout(resolve, 5)) }))

  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true)
  document.dispatchEvent(new Event("visibilitychange"))
  hidden.mockRestore()
  await waitFor(() => expect(requestTo("/perf/records")).toBeDefined())
  const { records } = JSON.parse(String(requestTo("/perf/records")!.body)) as { records: { area: string; name: string; trace: string; ms: number }[] }
  return records.filter(({ area }) => area === "browser.interaction")
}

const pickFolder = (folder: string) => act(() => vi.mocked(PiWorkspacePicker).mock.lastCall![0].onChange(folder))

type Route = (path: string, body: unknown) => Response | Promise<Response> | null

/** Answer the requests `route` answers (non-null), every other one through the fake thread backend. */
function answerRoutes(route: Route) {
  const threadBackend = vi.mocked(fetch).getMockImplementation()!
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input))
    const path = url.pathname.replace(/^.*\/api/, "")
    const { action, params } = Object.fromEntries(url.searchParams)
    const body = path === "/factory/read" ? { action, params: JSON.parse(params) } : typeof init?.body === "string" ? JSON.parse(init.body) : null
    return route(path, body) ?? threadBackend(input, init)
  })
}

let threadBackendFetch: typeof fetch
beforeAll(() => {
  installFakeThreadBackend()
  threadBackendFetch = vi.mocked(fetch).getMockImplementation()!
})

describe("PiTab", () => {
  beforeEach(() => {
    backend.harnesses = [PI, CODEX]
  })
  afterEach(() => {
    cleanup()
    resetFakeThreadBackend()
    vi.mocked(fetch).mockImplementation(threadBackendFetch)
    document.body.replaceChildren()
  })

  describe("in a repository without factory.yaml", () => {
    const FORM = {
      repo: "/w/repo", exists: false, branch: "main", blocked: null, hasUncommitted: false, unpushed: 62, text: "push: true\n", values: { push: true }, sections: {},
      fields: [{ path: ["push"], title: "Push merges", help: "Pushes the target", group: "Merging", isMain: true, control: "switch", default: true }],
    }
    const saved = vi.fn()
    beforeEach(() => {
      localStorage.clear()
      saved.mockClear()
      answerRoutes((path, body) => {
        const call = body as { action?: string } | null
        if (path === "/threads/branches") return Response.json({ current: "main", branches: [], no_worktree: "unconfigured" })
        if (call?.action === "config.form") return Response.json(FORM)
        if (call?.action === "config.save") {
          saved()
          return Response.json({ commit: "0123456789" })
        }
        return null
      })
    })

    it("asks for the setup first, and starts the thread once it is saved", async () => {
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      await screen.findByRole("button", { name: "Reasoning: low" })
      sendText("hello")
      expect(await screen.findByText(/62 local commits were never pushed/)).toBeInTheDocument()
      expect(bodiesOf("POST", "/threads")).toEqual([])
      fireEvent.click(screen.getByRole("button", { name: "Save" }))
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(1))
      expect(saved).toHaveBeenCalledTimes(1)
    })

    it("does not ask for a picked branch, which has a setup of its own", async () => {
      answerRoutes((path) => path === "/threads/branches" ? Response.json({ current: null, branches: ["feature"], no_worktree: "unconfigured" }) : null)
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      await screen.findByRole("button", { name: "Reasoning: low" })
      fireEvent.click(await screen.findByRole("button", { name: /^Branch/ }))
      fireEvent.click(await screen.findByText("feature"))
      sendText("hello")
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", branch: "feature" }]))
    })

    it("locks the composer while the branches are still read, so no second message starts a second thread", async () => {
      const { promise: read, resolve: answer } = Promise.withResolvers<void>()
      answerRoutes((path) => path === "/threads/branches" ? read.then(() => Response.json({ current: null, branches: [], no_worktree: "off" })) : null)
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      await screen.findByRole("button", { name: "Reasoning: low" })
      expect(composerEditor()).toHaveAttribute("contenteditable", "true")
      sendText("one")
      await waitFor(() => expect(composerEditor()).toHaveAttribute("contenteditable", "false"))
      expect(bodiesOf("POST", "/threads")).toEqual([])
      await act(async () => answer())
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(1))
    })

    it("reads the branches again after a refused start, so the next try fits the changed setup", async () => {
      let isOff = false
      const refused = vi.fn()
      answerRoutes((path, body) => {
        if (path === "/threads/branches") return Response.json(isOff ? { current: null, branches: [], no_worktree: "off" } : { current: "main", branches: ["main"], no_worktree: null })
        if (path !== "/threads" || !body || isOff) return null
        isOff = true
        refused(body)
        return Response.json({ detail: "worktree: false" }, { status: 409 })
      })
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      await screen.findByRole("button", { name: /^Branch/ })
      sendText("hello")
      expect(await screen.findByText(/worktree: false/)).toBeInTheDocument()
      await waitFor(() => expect(screen.queryByRole("button", { name: /^Branch/ })).toBeNull())
      sendText("hello")
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo" }]))
      expect(refused).toHaveBeenCalledExactlyOnceWith({ cwd: "/w/repo", branch: "main" })
    })

    describe("with page recording on", () => {
      /** Far longer than the test runs, so a record holding it stands out. */
      const WAIT_MS = 120_000
      let skippedMs = 0
      beforeEach(() => {
        startPageRecording()
        cancelInteraction("app_load")
        vi.mocked(fetch).mockClear()
        skippedMs = 0
        const now = performance.now.bind(performance)
        const clock = vi.spyOn(performance, "now").mockImplementation(() => now() + skippedMs)
        onTestFinished(() => clock.mockRestore())
      })
      const sendMsOf = async () => (await recordedFirstMessage()).find(({ name }) => name === "send.own_message")!.ms

      it("leaves the time the setup question stood open out of the first message's send", async () => {
        render(<OwnedPiTab draft={{}} />)
        await waitFor(() => expect(bodiesOf("GET", "/threads/defaults").length).toBeGreaterThan(0))
        sendText("hello")
        await screen.findByText(/62 local commits were never pushed/)
        skippedMs += WAIT_MS
        fireEvent.click(screen.getByRole("button", { name: "Not now" }))

        expect(await sendMsOf()).toBeLessThan(WAIT_MS)
      })

      it("counts a send whose setup was put off earlier from its start, a slow read of the branches included", async () => {
        localStorage.setItem("factory-setup-declined:/w/repo", "1")
        const { promise: read, resolve: answer } = Promise.withResolvers<void>()
        answerRoutes((path) => path === "/threads/branches" ? read.then(() => Response.json({ current: "main", branches: [], no_worktree: "unconfigured" })) : null)
        render(<OwnedPiTab draft={{}} />)
        await waitFor(() => expect(bodiesOf("GET", "/threads/defaults").length).toBeGreaterThan(0))
        sendText("hello")
        await waitFor(() => expect(composerEditor()).toHaveAttribute("contenteditable", "false"))
        skippedMs += WAIT_MS
        await act(async () => answer())

        expect(await sendMsOf()).toBeGreaterThanOrEqual(WAIT_MS)
      })
    })

    it("starts without the setup on Not now, and does not ask again", async () => {
      const first = render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      await screen.findByRole("button", { name: "Reasoning: low" })
      sendText("hello")
      // The loading form has a button of the same name, which the loaded one replaces
      await screen.findByText(/62 local commits were never pushed/)
      fireEvent.click(screen.getByRole("button", { name: "Not now" }))
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(1))
      expect(saved).not.toHaveBeenCalled()

      first.unmount()
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      await screen.findByRole("button", { name: "Reasoning: low" })
      sendText("again")
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(2))
    })
  })

  it("shows the backend's default, starts a thread without a model, then sends the first message to it", async () => {
    const onViewChange = vi.fn()
    const { rerender } = render(<PiTab view={NEW_VIEW} onViewChange={onViewChange} {...TAB_PROPS} slots={topBarSlots()} />)
    expect(await screen.findByRole("button", { name: "Reasoning: low" })).toBeInTheDocument()
    expect(bodiesOf("GET", "/threads/defaults")).toHaveLength(1)
    sendText("hello")

    await waitFor(() => expect(onViewChange).toHaveBeenCalledWith({ repo: "/w/repo", threadId: "t-new" }))
    expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo" }])
    rerender(<PiTab view={{ repo: "/w/repo", threadId: "t-new" }} onViewChange={onViewChange} {...TAB_PROPS} />)
    socket()
    await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toMatchObject([{ text: "hello", images: [], mode: "prompt" }]))
  })

  it("records a new session until it is ready, its creation and its first message each under the trace of its own wait", async () => {
    startPageRecording()
    cancelAllInteractions() // the case before leaves its new session running
    const traceOf = (path: string) => new Headers(requestTo(path)?.headers).get("X-Trace-Id")
    render(<OwnedPiTab draft={{}} />)
    await waitFor(() => expect(bodiesOf("GET", "/threads/defaults").length).toBeGreaterThan(0))
    sendText("hello")
    const interactions = await recordedFirstMessage()

    expect(interactions.map(({ name, trace }) => [name, trace])).toEqual([
      ["new_session.ready", traceOf("/threads")],
      ["send.own_message", traceOf("/threads/t-new/send")],
    ])
  })

  it("starts on the checkout's branch, or on another one picked beside the repository", async () => {
    answerRoutes((path) => (path === "/threads/branches" ? Response.json({ current: "work", branches: ["main", "work"] }) : null))
    const start = async (pick: string | null) => {
      const view = render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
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
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
    await waitFor(() => expect(bodiesOf("GET", "/threads/defaults")).toHaveLength(1))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual(posted))
  })

  describe("with agents", () => {
    const WRITER = { id: "own:writer", version: null, name: "Writer", description: "Writes prose", source: "own", origin: null, issues: [] }
    const REVIEWER = {
      id: "library:reviewer", version: "v1", name: "Reviewer", description: "Reads changes", source: "library", origin: "acme/agents",
      issues: [{ kind: "sign_in", login: "connector:notion", text: "Notion is not signed in" }],
    }
    const LAST_MODEL = "openrouter/acme/model-x"
    const AGENT_DEFAULTS: ThreadDefaults = { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "high", modelPlace: "agent" }

    /** Answer the agent list, and the defaults per agent through `defaultsOf`. */
    function answerAgents(defaultsOf: (agent: string | null) => Response | Promise<Response> = () => Response.json(THREAD_DEFAULTS)) {
      const threadBackend = vi.mocked(fetch).getMockImplementation()!
      vi.mocked(fetch).mockImplementation(async (input, init) => {
        const { pathname, searchParams } = new URL(String(input))
        if (pathname.endsWith("/pi/agents")) return Response.json([WRITER, REVIEWER])
        if (pathname.endsWith("/threads/defaults")) return defaultsOf(searchParams.get("agent"))
        if (pathname.endsWith("/settings")) return Response.json({ last_model: LAST_MODEL })
        return threadBackend(input, init)
      })
    }
    async function pickAgent(name: string) {
      fireEvent.click(await screen.findByRole("button", { name: /^Agent: / }))
      fireEvent.click(await screen.findByRole("option", { name: new RegExp(`^${name}`) }))
    }
    beforeEach(() => { login.hasHostAccess = true })
    afterEach(() => { login.hasHostAccess = false })

    it.each([
      { picked: null, posted: { cwd: "/w/repo" } },
      { picked: "Reviewer", posted: { cwd: "/w/repo", agent: REVIEWER.id } },
    ])("starts with the picked agent ($picked), without the field when none was picked", async ({ picked, posted }) => {
      setUserSetting("last_model", "")
      answerAgents()
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} />)
      if (picked) await pickAgent(picked)
      else expect(await screen.findByRole("button", { name: "Agent: Coding" })).toBeInTheDocument()
      sendText("hello")
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([posted]))
    })

    it("shows and starts on the model the agent sets, not on the last used one", async () => {
      setUserSetting("last_model", LAST_MODEL)
      answerAgents((agent) => Response.json(agent === WRITER.id ? AGENT_DEFAULTS : THREAD_DEFAULTS))
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      expect(await screen.findByRole("button", { name: /^Model: .*model-x/ })).toBeInTheDocument()
      await pickAgent("Writer")
      expect(await screen.findByRole("button", { name: "Reasoning: high" })).toBeInTheDocument()
      sendText("hello")
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", agent: WRITER.id }]))
    })

    it("waits for the agent's defaults instead of sending the last used model over them", async () => {
      setUserSetting("last_model", LAST_MODEL)
      const { promise: areAgentDefaultsAnswered, resolve: answerDefaults } = Promise.withResolvers<void>()
      answerAgents(async (agent) => {
        if (agent === null) return Response.json(THREAD_DEFAULTS)
        await areAgentDefaultsAnswered
        return Response.json(AGENT_DEFAULTS)
      })
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      expect(await screen.findByRole("button", { name: /^Model: .*model-x/ })).toBeInTheDocument()
      await pickAgent("Writer")
      sendText("hello")
      await waitFor(() => expect(composerEditor()).toHaveAttribute("aria-disabled", "true"))
      expect(bodiesOf("POST", "/threads")).toEqual([])
      answerDefaults()
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", agent: WRITER.id }]))
    })

    it("names why a vanished agent starts no thread and keeps the draft", async () => {
      setUserSetting("last_model", LAST_MODEL)
      answerAgents((agent) => agent ? Response.json({ detail: "Unknown agent own:writer" }, { status: 404 }) : Response.json(THREAD_DEFAULTS))
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
      expect(await screen.findByRole("button", { name: /^Model: .*model-x/ })).toBeInTheDocument()
      await pickAgent("Writer")
      sendText("hello")
      expect(await screen.findByText("Unknown agent own:writer")).toHaveClass("text-danger")
      await waitFor(() => expect(draftText(composerEditor())).toBe("hello"))
      expect(bodiesOf("POST", "/threads")).toEqual([])
    })

    it("takes the picked agent along to another folder", async () => {
      setUserSetting("last_model", "")
      answerAgents()
      const onFolder = vi.fn()
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} onFolder={onFolder} />)
      await pickAgent("Writer")
      pickFolder("/w/other")
      const [folder, draft] = onFolder.mock.lastCall!
      cleanup()

      render(<PiTab view={{ repo: folder, threadId: null }} onViewChange={vi.fn()} {...TAB_PROPS} carried={draft} />)
      expect(await screen.findByRole("button", { name: "Agent: Writer" })).toBeInTheDocument()
      sendText("hello")
      await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/other", agent: WRITER.id }]))
    })

    const [SIGN_IN_ISSUE] = REVIEWER.issues

    /** A backend whose agent has `SIGN_IN_ISSUE` until its login, offered by two methods, is signed in, which a started flow does at once. */
    function answerSignIn() {
      const issue = SIGN_IN_ISSUE
      let isSignedIn = false
      const flow = { id: "flow-1", login: issue.login, state: "done", question: null, page: null, deviceCode: null, progress: null, error: null }
      answerRoutes((path) => {
        const issues = isSignedIn ? [] : [issue]
        if (path === "/pi/agents") return Response.json([WRITER, { ...REVIEWER, issues }])
        if (path === "/threads/t-agent/configuration") return Response.json({ issues })
        if (path === "/logins") {
          const methods = [{ method: "key", label: "Key" }, { method: "browser", label: "Browser" }]
          return Response.json([{ id: issue.login, label: "Notion", state: isSignedIn ? "signed_in" : "signed_out", methods, canSignOut: isSignedIn, note: null }])
        }
        if (path !== "/logins/sign-in") return null
        isSignedIn = true
        return Response.json(flow)
      })
    }
    async function signInAtIssue() {
      fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
      const method = await screen.findByRole("button", { name: "Browser" })
      fireEvent.mouseDown(method)
      fireEvent.click(method)
      await waitFor(() => expect(screen.queryByText(SIGN_IN_ISSUE.text)).toBeNull())
    }

    it("signs in at an agent's issue without picking the agent or closing the list, and reads the agents again", async () => {
      answerSignIn()
      render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} />)
      fireEvent.click(await screen.findByRole("button", { name: "Agent: Coding" }))
      await signInAtIssue()
      expect(screen.queryByText("Sign in to Notion")).toBeNull()
      expect(screen.getByRole("option", { name: /^Reviewer/ })).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Agent: Coding" })).toBeInTheDocument()
    })

    it("signs in at an issue of a running thread's agent and reads its issues again", async () => {
      answerSignIn()
      const agent = { id: REVIEWER.id, version: "v1", name: "Reviewer" }
      backend.threads.set("t-agent", { summary: threadSummary("t-agent", { agent }), items: [] })
      render(<PiTab view={{ repo: "/w/repo", threadId: "t-agent" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
      socket()
      fireEvent.click(await screen.findByRole("button", { name: "Agent: Reviewer" }))
      await signInAtIssue()
      expect(await screen.findByText("No issues")).toBeInTheDocument()
    })

    it("names a thread's deleted agent and shows the reason when opened", async () => {
      const agent = { id: WRITER.id, version: null, name: "Writer" }
      backend.threads.set("t-agent", { summary: threadSummary("t-agent", { agent }), items: [] })
      answerRoutes((path) => path === "/threads/t-agent/configuration" ? Response.json({ detail: "The agent was deleted" }, { status: 404 }) : null)
      render(<PiTab view={{ repo: "/w/repo", threadId: "t-agent" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
      socket()
      fireEvent.click(await screen.findByRole("button", { name: "Agent: Writer" }))
      expect(await screen.findByText("The agent was deleted")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Agent: Writer" })).toBeInTheDocument()
    })
  })

  it("announces the session it will create once text is typed, again only when a choice changes it", async () => {
    const announced = () => bodiesOf("POST", "/threads/expected")
    answerRoutes((path) => {
      if (path === "/settings") return Response.json({})
      return path === "/threads/branches" ? Response.json({ current: "main", branches: ["main", "next"], no_worktree: null }) : null
    })
    await loadUserSettings()
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
    fireEvent.click(await screen.findByRole("button", { name: "Reasoning: low" }))
    fireEvent.click(screen.getByRole("menuitemradio", { name: "high" }))
    fireEvent.click(await screen.findByRole("button", { name: "Branch: main" }))
    typeInto(composerEditor(), "  ")
    expect(announced()).toEqual([])

    typeInto(composerEditor(), "h")
    await waitFor(() => expect(announced()).toHaveLength(1))
    const startViewRenders = vi.mocked(PiWorkspacePicker).mock.calls.length
    typeInto(composerEditor(), "hel")
    typeInto(composerEditor(), "hello")
    expect(vi.mocked(PiWorkspacePicker).mock.calls).toHaveLength(startViewRenders)

    fireEvent.click(await screen.findByText("next"))
    await waitFor(() => expect(announced()).toHaveLength(2))
    sendText("hello")
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(1))
    const model = { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "high" }
    expect(announced()).toEqual([{ cwd: "/w/repo", model, branch: "main" }, { cwd: "/w/repo", model, branch: "next" }])
    expect(bodiesOf("POST", "/threads")).toEqual([announced()[1]])
  })

  it("starts on the catalog model and thinking level picked in the empty tab's top bar", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)

    fireEvent.click(await screen.findByRole("button", { name: "Reasoning: low" }))
    fireEvent.click(screen.getByRole("menuitemradio", { name: "high" }))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "high" } }]))
  })

  it("offers only the catalog models the harness serves and starts on a typed OpenRouter model", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)

    fireEvent.click(await screen.findByRole("button", { name: /^Model: / }))
    fireEvent.click(screen.getByRole("button", { name: "OpenRouter" }))
    expect(screen.queryByRole("menuitemradio", { name: "acme/gone" })).toBeNull()
    fireEvent.click(screen.getByRole("menuitemradio", { name: "acme/model-x" }))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "pi-bare", model: "openrouter/acme/model-x", thinking: null } }]))
  })

  it("starts on another harness picked in the model dropdown, on its first model", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)

    fireEvent.click(await screen.findByRole("button", { name: /^Model: / }))
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    fireEvent.click(screen.getByRole("radio", { name: "Codex" }))
    sendText("hello")

    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "codex-bare", model: "gpt-5", thinking: "low" } }]))
  })

  it("takes the model picked in the launcher along to another folder", async () => {
    const onFolder = vi.fn()
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} onFolder={onFolder} slots={topBarSlots()} />)
    fireEvent.click(await screen.findByRole("button", { name: "Reasoning: low" }))
    fireEvent.click(screen.getByRole("menuitemradio", { name: "high" }))
    pickFolder("/w/other")
    const [folder, draft] = onFolder.mock.lastCall!
    cleanup()

    render(<PiTab view={{ repo: folder, threadId: null }} onViewChange={vi.fn()} {...TAB_PROPS} carried={draft} />)
    await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).not.toHaveLength(0))
    sendText("hello")
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/other", model: { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "high" } }]))
  })

  it("stays in its folder while a file uploads, and says so", async () => {
    const onFolder = vi.fn()
    const answered = vi.mocked(fetch).getMockImplementation()!
    vi.mocked(fetch).mockImplementation((input, init) => String(input).includes("/files/upload") ? new Promise(() => {}) : answered(input, init))
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} onFolder={onFolder} />)
    const image = new File(["frog"], "frog.png", { type: "image/png" })
    fireEvent.paste(composerEditor(), { clipboardData: { files: [image], items: [{ type: image.type, getAsFile: () => image }], getData: () => "" } })
    pickFolder("/w/other")

    expect(onFolder).not.toHaveBeenCalled()
    expect(await screen.findByText(/still uploading/)).toBeInTheDocument()
  })

  it("keeps an empty tab's draft per repo", () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} />)
    typeInto(composerEditor(), "half a thought")
    expect(localStorage.getItem("gigachad:draft:pi:new:/w/repo")).toBe("half a thought")
  })

  it("uploads an empty tab's image under a conversation without slashes, which the backend refuses", async () => {
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} />)
    const image = new File(["frog"], "frog.png", { type: "image/png" })
    fireEvent.paste(composerEditor(), { clipboardData: { files: [image], items: [{ type: image.type, getAsFile: () => image }], getData: () => "" } })

    const uploadUrl = () => vi.mocked(fetch).mock.calls.map(([input]) => new URL(String(input))).findLast(({ pathname }) => pathname.endsWith("/files/upload"))
    await waitFor(() => expect(uploadUrl()?.searchParams.get("chat_id")).toBe("pi:new:-w-repo"))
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

  it("shows why a start failed with the composer's notices", async () => {
    backend.create = async () => Response.json({ detail: "/w/repo is not a folder" }, { status: 404 })
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} />)
    await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
    sendText("hello")
    expect(await screen.findByText("/w/repo is not a folder")).toHaveClass("text-danger")
  })

  it("starts on the harness kept for new sessions, over the last used model", async () => {
    setUserSetting("last_model", "openrouter/acme/model-x")
    setUserSetting("launch_model", { harness: "codex-bare", model: "gpt-5", thinking: "high" })
    render(<PiTab view={NEW_VIEW} onViewChange={vi.fn()} {...TAB_PROPS} slots={topBarSlots()} />)
    await screen.findByRole("button", { name: "Reasoning: high" })
    sendText("hello")
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toEqual([{ cwd: "/w/repo", model: { harness: "codex-bare", model: "gpt-5", thinking: "high" } }]))
  })

  it("takes a chat's images and model, keeps them over a failed start, and sends them once the thread exists", async () => {
    const sent = attachImageToNewSession()
    backend.create = async () => Response.json({ detail: "The engine is down" }, { status: 503 })
    render(<OwnedPiTab draft={{ model: "openrouter/acme/model-x", thinking: "high" }} />)
    expect(await screen.findByRole("button", { name: "Preview img-01.png" })).toBeInTheDocument()
    await waitFor(() => expect(bodiesOf("GET", "/threads/harnesses")).toHaveLength(1))
    sendText("what is this")
    expect(await screen.findByText("The engine is down")).toHaveClass("text-danger")
    await waitFor(() => expect(draftText(composerEditor())).toBe("what is this"))

    backend.create = null
    pressKey(composerEditor(), "Enter")
    await waitFor(() => expect(bodiesOf("POST", "/threads")).toHaveLength(2))
    expect(bodiesOf("POST", "/threads")[1]).toEqual({ cwd: "/w/repo", model: { harness: "pi-bare", model: "openrouter/acme/model-x", thinking: null } })
    await waitFor(() => expect(threadViewProps().threadId).toBe("t-new"))
    socket()
    await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toMatchObject([{ text: "what is this", images: [sent], mode: "prompt" }]))
  })

  it("puts a first message whose send failed into the created thread's composer, a resend goes to that thread", async () => {
    const sent = attachImageToNewSession()
    let isSendRefused = true
    answerRoutes((path) => (path === "/threads/t-new/send" && isSendRefused ? Response.json({ detail: "The send failed" }, { status: 500 }) : null))
    render(<OwnedPiTab draft={{}} />)
    expect(await screen.findByRole("button", { name: "Preview img-01.png" })).toBeInTheDocument()
    sendText("what is this")
    await waitFor(() => expect(threadViewProps().threadId).toBe("t-new"))
    socket()

    expect(await screen.findByText("The send failed")).toHaveClass("text-danger")
    expect(await screen.findByRole("button", { name: "Preview img-01.png" })).toBeInTheDocument()
    expect(draftText(composerEditor())).toBe("what is this")

    isSendRefused = false
    pressKey(composerEditor(), "Enter")
    await waitFor(() => expect(bodiesOf("POST", "/threads/t-new/send")).toMatchObject([{ text: "what is this", images: [sent], mode: "prompt" }]))
    expect(bodiesOf("POST", "/threads")).toHaveLength(1)
  })

  it("shows a large paste as a chip above the thread's composer and sends it with the prompt", async () => {
    backend.threads.set("t1", { summary: threadSummary("t1"), items: [] })
    const code = Array.from({ length: 200 }, (_, line) => `const value${line} = ${line}`).join("\n")
    render(<PiTab view={{ repo: "/w/repo", threadId: "t1" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    fireEvent.paste(await screen.findByRole("textbox"), { clipboardData: { files: [], items: [], getData: () => code } })
    expect(screen.getByRole("button", { name: "Remove pasted text · 200 lines" })).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole("textbox")).not.toHaveAttribute("aria-disabled", "true"))
    sendText("review this")
    await waitFor(() => expect(bodiesOf("POST", "/threads/t1/send")).toMatchObject([{ text: `review this\n\n${code}`, images: [], mode: "prompt" }]))
  })

  it("steers a running thread and runs a listed command as the harness's", async () => {
    backend.threads.set("t2", { summary: threadSummary("t2", { status: "running" }), items: [] })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t2" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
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
    render(<PiTab view={{ repo: "/w/repo", threadId: "t3" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()
    expect(await screen.findByText(/^0\.16\$/)).toHaveTextContent("0.16$·75% cached")
  })

  it("reads a pre-thread Pi session that is no thread read-only, opening no thread of its own", async () => {
    const onViewChange = vi.fn()
    render(<PiTab view={{ repo: "repo", sessionId: "s1" }} onViewChange={onViewChange} {...TAB_PROPS} />)
    expect(screen.getByText("Opening session…")).toBeInTheDocument()
    await waitFor(() => expect(bodiesOf("GET", "/threads/legacy/s1/items")).toHaveLength(1))
    expect(backend.requests.filter((request) => request.method === "POST")).toEqual([])
    expect(onViewChange).not.toHaveBeenCalled()
  })

  it("rewrites a pre-thread tab to the listed thread of its session", async () => {
    backend.threads.set("s1", { summary: threadSummary("s1"), items: [] })
    const onViewChange = vi.fn()
    render(<PiTab view={{ repo: "/w/repo", sessionId: "s1" }} onViewChange={onViewChange} {...TAB_PROPS} />)
    await waitFor(() => expect(onViewChange).toHaveBeenCalledWith({ repo: "/w/repo", threadId: "s1" }))
  })

  it("passes every thread part to the thread view", async () => {
    backend.threads.set("t4", { summary: threadSummary("t4"), items: [] })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t4" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()
    await waitFor(() => expect(bodiesOf("GET", "/threads/t4/items")).toHaveLength(1))

    const props = threadViewProps()
    expect(props.onShell).toBeTypeOf("function")
    expect(props.onSideQuestion).toBeTypeOf("function")
    await waitFor(() => {
      const { turnActions } = threadViewProps()
      expect(turnActions?.onRemoveFrom).toBeTypeOf("function")
      expect(turnActions?.onEdit).toBeTypeOf("function")
    })
    expect(props.search?.scrollRef).toBeDefined()
    expect(props.aside).toBeDefined()
    // A Pi thread without Pi's context-usage widget has no breakdown yet
    expect(props).toHaveProperty("contextBreakdown", null)
  })

  it("offers the agent's browser and the preview in the side panel, and names its thread to the sidebar's overviews", async () => {
    const { id, turn } = userItem("i1", "turn-1", "")
    const browserCall: TranscriptItem = { id, turn, at: new Date().toISOString(), type: "tool_call", callId: "c1", name: "mcp__gigachad__browser", input: {} }
    backend.threads.set("t9", { summary: threadSummary("t9"), items: [browserCall] })
    const preview = { state: "stopped", url: null, agent_url: "http://127.0.0.1:8150", error: null, app: false }
    const workspace = openWorkspace({ title: "Work", branch: "work", path: "/w/worktree" })
    answerRoutes((path) => path === "/threads/t9/workspace" ? Response.json({ workspace, preview }) : null)
    render(<PiTab view={{ repo: "/w/repo", threadId: "t9" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    expect(await screen.findByRole("button", { name: "Panel: Browser" })).toBeInTheDocument()
    expect(await screen.findByRole("button", { name: "Panel: Preview" })).toBeInTheDocument()
    expect(frontThread.get()).toMatchObject({ threadId: "t9", repo: "/w/repo" })
    const isFindingsOpen = () => openViews.get().some((view) => view.kind === "findings" && view.dockedIn === SIDEBAR_DOCK)
    fireEvent.keyDown(document.body, { key: "i" })
    expect(isFindingsOpen()).toBe(true)
    fireEvent.keyDown(document.body, { key: "i" })
    expect(isFindingsOpen()).toBe(false)
  })

  it("offers a worktree session's own files, and names its main checkout to the overviews", async () => {
    const cwd = "/w/worktrees/repo/fix"
    backend.threads.set("t11", { summary: threadSummary("t11", { cwd }), items: [] })
    const repository = { name: "repo", path: "/w/repo", worktrees_path: "/w/worktrees/repo" }
    answerRoutes((path) => path === "/pi/repos" ? Response.json([repository]) : null)
    // As a list opens it: the view names the worktree
    render(<PiTab view={{ repo: cwd, threadId: "t11" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    await waitFor(() => expect(frontThread.get()).toMatchObject({ threadId: "t11", repo: "/w/repo" }))
  })

  it("completes @ from the worktree of a session started in the main checkout", async () => {
    backend.threads.set("t12", { summary: threadSummary("t12", { cwd: "/w/worktrees/repo/fix" }), items: [] })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t12" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    const asked = () => vi.mocked(fetch).mock.calls.map(([input]) => String(input instanceof Request ? input.url : input))
    await waitFor(() => expect(asked()).toContainEqual(expect.stringContaining(`/pi/files?cwd=${encodeURIComponent("/w/worktrees/repo/fix")}`)))
  })

  it("opens a thread of an earlier engine with its subagent records, and shows no subagent list", async () => {
    const call = (callId: string, name: string, output: string): TranscriptItem[] => [
      { id: callId, turn: "turn-1", at: "", type: "tool_call", callId, name, input: {} },
      { id: `${callId}:result`, turn: "turn-1", at: "", type: "tool_result", callId, output, isError: false },
    ]
    const widget = (prefix: string, value: object) => JSON.stringify({ lines: [`${prefix}:${JSON.stringify(value)}`] })
    const run = { id: "run-1", agent: "background-scout", state: "running" }
    const result = { content: [], details: { results: [{ agent: "foreground-scout", index: 0, exitCode: 0 }] } }
    backend.threads.set("t10", {
      summary: threadSummary("t10"),
      items: [
        userItem("u1", "turn-1", "look around"),
        ...call("w1", "pi.widget/subagent-async", widget("PI_SUBAGENT_ASYNC_JSON", { runs: [run] })),
        ...call("w2", "pi.widget/subagent-inspect", widget("PI_SUBAGENT_INSPECT_JSON", { requestId: "r1" })),
        ...call("c1", "subagent", JSON.stringify(result)),
        { id: "a1", turn: "turn-1", at: "", type: "assistant", text: "I looked around." },
      ],
    })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t10" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    expect(await screen.findByText("I looked around.")).toBeInTheDocument()
    expect(screen.getByText("look around")).toBeInTheDocument()
    expect(screen.queryByText("background-scout")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Clear finished subagents" })).not.toBeInTheDocument()
  })

  it("adds what the thread's factory agents cost in brackets", async () => {
    backend.threads.set("t5", {
      summary: threadSummary("t5"),
      items: [userItem("u1", "turn-1", "look around")],
      usage: { inputTokens: 100, outputTokens: 50, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: 0.16 },
    })
    const wavesList = { version: 1, waveRows: [], activeAgents: [], cost: 1, brainstormRef: null }
    answerRoutes((path, body) => {
      const isWavesListOfThread = path === "/factory/read" && JSON.stringify(body) === JSON.stringify({ action: "waves.list", params: { origin: "t5", parts: ["waveRows", "activeAgents", "cost", "brainstormRef"] } })
      return isWavesListOfThread ? Response.json(wavesList) : null
    })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t5" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    expect(await screen.findByText(/^0\.16\$/)).toHaveTextContent("0.16$ (1.00$)")
  })

  it("reads the factory's work under the harness's own session id, beside the thread id", async () => {
    backend.threads.set("t6", { summary: threadSummary("t6", { harnessSessionId: "pi-session-6" }), items: [userItem("u1", "turn-1", "hi")] })
    const origins: string[] = []
    answerRoutes((path, body) => {
      const { action, params } = (body ?? {}) as { action?: string; params?: { origin?: string } }
      if (path !== "/factory/read" || action !== "waves.list") return null
      origins.push(params?.origin ?? "")
      return Response.json({ version: 1, waveRows: [], activeAgents: [], cost: null, brainstormRef: null })
    })
    render(<PiTab view={{ repo: "/w/repo", threadId: "t6" }} onViewChange={vi.fn()} {...TAB_PROPS} />)
    socket()

    await waitFor(() => expect(origins).toContain("pi-session-6"))
    expect(origins).toContain("t6")
  })
})
