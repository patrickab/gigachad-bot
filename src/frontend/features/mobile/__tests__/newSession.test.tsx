// The phone's new-session screen: what starts an agent, a chat or a factory task, and what keeps the typed text.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { Harness } from "@/lib/domain/threads"

const router = vi.hoisted(() => ({ replace: vi.fn(), push: vi.fn(), back: vi.fn() }))
const backend = vi.hoisted(() => ({
  announceThread: vi.fn(), createThread: vi.fn(), startTask: vi.fn(), sendToThread: vi.fn(), fetchThreadDefaults: vi.fn(), fetchThreadBranches: vi.fn(), saveChat: vi.fn(),
  uploadFactoryImage: vi.fn(), runThreadShell: vi.fn(),
}))
const REPOSITORIES = vi.hoisted(() => [{ path: "/w/repo", name: "repo", worktrees_path: "/w/worktrees/repo" }])
const HARNESSES = vi.hoisted(() => [{
  id: "pi-bare", label: "Pi", available: true, capabilities: [],
  models: [{ id: "anthropic/opus", label: "Opus", thinkingLevels: [], contextWindow: null }, { id: "openai/gpt", label: "GPT", thinkingLevels: [], contextWindow: null }],
}] satisfies Harness[])

const fetchHosts = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client/api/system", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client/api/system")>()), fetchHosts }))
vi.mock("next/navigation", () => ({ useRouter: () => router, usePathname: () => "/m/new" }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), ...backend, harnessesResource: { load: catalog.load } }))
vi.mock("@/features/threads/sessionCheckouts", () => ({
  usePiRepositories: () => REPOSITORIES,
  usePiRepositoriesRead: () => ({ repositories: REPOSITORIES, isSettled: true }),
  piSessionRepository: () => undefined,
}))
vi.mock("@/features/threads/threadSessions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/features/threads/threadSessions")>()),
  useSessionRows: () => ({ rows: [], loading: false, error: null, retry: () => {} }),
}))
const catalog = vi.hoisted(() => ({ isRead: true, load: vi.fn() }))
vi.mock("@/features/threads/threadLists", () => ({ useHarnessCatalog: () => ({ harnesses: catalog.isRead ? HARNESSES : [], isSettled: catalog.isRead }) }))
vi.mock("@/features/factory/useFactoryTasks", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/features/factory/useFactoryTasks")>()), startTask: backend.startTask }))

import { chatDraftKey } from "../chat/newChat"
import { readDraft, threadDraftKey, updateDraft } from "../drafts"
import { NewSession } from "../new/NewSession"
import { setUserSetting } from "@/lib/settings/userSettings"

const CATALOG = { ollama: [], providers: [{ label: "OpenAI", provider_id: "openai", models: ["gpt"], source: null }], unavailable: [], defaults: {}, tab_order: [] }
const LAST_MODEL = "openai/gpt"
const AGENTS = [{
  id: "own:reviewer", version: null, name: "Reviewer", description: "Reads a change", source: "own", origin: null,
  issues: [{ kind: "sign_in", login: "connector:notion", text: "Notion is not signed in" }],
}]

const LOGINS = [{
  id: "connector:notion", label: "Notion", state: "signed_out", canSignOut: false, note: null,
  methods: [{ method: "key", label: "Key" }, { method: "browser", label: "Browser" }],
}]

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const path = new URL(input instanceof Request ? input.url : String(input), "http://localhost").pathname
  const body = path === "/api/models" ? CATALOG : path === "/api/settings" ? { last_model: LAST_MODEL }
    : path === "/api/projects" ? { projects: [{ slug: "physics", name: "Physics", archived: false }] }
    : path === "/api/pi/agents" ? AGENTS
    : path === "/api/logins" ? LOGINS
    : path === "/api/factory/call" ? { repos: ["/w/repo"] } : []
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

vi.stubGlobal("fetch", vi.fn(fakeFetch))

const field = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Message" })
const type = (text: string) => fireEvent.change(field(), { target: { value: text } })
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))

/** Open the screen by an address, as a tap or a reload does. */
async function open(address?: string) {
  if (address) window.history.replaceState(null, "", address)
  const text = new URL(window.location.href).searchParams.get("text") ?? ""
  const view = render(<NewSession kind="agent" repo="/w/repo" text={text} />)
  await screen.findByRole("button", { name: "Project: repo" })
  return view
}

async function pickReviewer() {
  press("Agent: Coding")
  fireEvent.click(await screen.findByRole("button", { name: /Reviewer.*Reads a change.*Notion is not signed in/ }))
}

const HERE = { name: "desk", address: "desk.ts.net", is_current: true, origin: null }
const LAB = { name: "lab", address: "lab.ts.net", is_current: false, origin: "https://lab.ts.net" }

describe("NewSession", () => {
  beforeEach(async () => {
    // Attached files outlive the screen
    updateDraft("new", { text: "", files: [], outgoing: null, error: null })
    setUserSetting("launch_model", null)
    setUserSetting("last_model", LAST_MODEL)
    vi.clearAllMocks()
    fetchHosts.mockResolvedValue([HERE])
    catalog.isRead = true
    backend.announceThread.mockResolvedValue(undefined)
    backend.createThread.mockResolvedValue({ threadId: "t1" })
    backend.sendToThread.mockResolvedValue(undefined)
    backend.saveChat.mockResolvedValue(undefined)
    backend.fetchThreadDefaults.mockResolvedValue({ harness: "pi-bare", model: "anthropic/opus", thinking: null, modelPlace: "user" })
    backend.fetchThreadBranches.mockResolvedValue({ current: "main", branches: ["main", "next"] })
  })

  it("keeps what was typed onto a link's text across a switch of the kind and a reload", async () => {
    const view = await open("/m/new?text=a.ts%3A%20")
    expect(field().value).toBe("a.ts: ")
    type("a.ts: a long request")
    const task = screen.queryByRole("tab", { name: "Factory task" }) ?? screen.getByText("Factory task")
    fireEvent.click(task)
    await screen.findByText("What should the factory do?")
    expect(field().value).toBe("a.ts: a long request")
    type("my own words")
    view.unmount()
    await open()
    expect(field().value).toBe("my own words")
  })

  it("adds a link's text to an unsent draft, and replaces a link's text left as it was", async () => {
    (await open("/m/new?text=a.ts%3A%20")).unmount()
    const second = await open("/m/new?text=b.ts%3A%20")
    expect(field().value).toBe("b.ts: ")
    type("unsent")
    second.unmount()
    await open("/m/new?text=c.ts%3A%20")
    expect(field().value).toBe("unsent\n\nc.ts: ")
  })

  it("starts an agent on the user's last model and the shown branch, and reuses its thread after a refused message", async () => {
    backend.sendToThread.mockRejectedValueOnce(new Error("engine is away"))
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await screen.findByText(/engine is away/)
    expect(field().value).toBe("build it")
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/m/thread?id=t1"))
    expect(backend.createThread).toHaveBeenCalledTimes(1)
    expect(backend.createThread).toHaveBeenCalledWith({ cwd: "/w/repo", branch: "main", model: expect.objectContaining({ harness: "pi-bare", model: "openai/gpt" }) })
    expect(backend.sendToThread).toHaveBeenLastCalledWith("t1", "build it", [], "prompt", expect.any(String))
  })

  it("repeats an unchanged first message under its key, and sends a changed one under a new key", async () => {
    backend.sendToThread.mockRejectedValue(new Error("no answer"))
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    for (const text of ["build it", "build it", "build it well"]) {
      type(text)
      press("Send")
      await screen.findByText(/no answer/)
    }
    const [first, repeat, changed] = backend.sendToThread.mock.calls.map(([, , , , key]) => key)
    expect(repeat).toBe(first)
    expect(changed).not.toBe(first)
  })

  it("runs a typed shell command in the new thread instead of sending it to the agent", async () => {
    backend.runThreadShell.mockResolvedValue(undefined)
    await open("/m/new")
    type("!!git status")
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/m/thread?id=t1"))
    expect(backend.runThreadShell).toHaveBeenCalledWith("t1", "git status", false)
    expect(backend.sendToThread).not.toHaveBeenCalled()
  })

  it("opens the thread while its first command still runs, and puts one that fails into the thread's draft with the reason", async () => {
    const running = Promise.withResolvers<void>()
    backend.runThreadShell.mockReturnValue(running.promise)
    await open("/m/new")
    type("!make build")
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/m/thread?id=t1"))
    await act(async () => running.reject(new Error("no such folder")))
    expect(readDraft(threadDraftKey("t1"))).toMatchObject({ text: "!make build", error: "no such folder" })
    expect(field().value).toBe("")
  })

  it("shows the first shell command as on its way in the thread's field until it has run", async () => {
    const running = Promise.withResolvers<void>()
    backend.runThreadShell.mockReturnValue(running.promise)
    backend.createThread.mockResolvedValueOnce({ threadId: "t-shell" })
    await open("/m/new")
    type("!npm test")
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/m/thread?id=t-shell"))
    expect(readDraft(threadDraftKey("t-shell")).outgoing).toMatchObject({ text: "!npm test" })
    await act(async () => running.resolve())
    expect(readDraft(threadDraftKey("t-shell"))).toMatchObject({ text: "", outgoing: null })
  })

  it("announces the agent session it will create once per choice, and neither a chat nor a factory task", async () => {
    backend.announceThread.mockRejectedValue(new Error("backend is away"))
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    fireEvent.click(screen.getByText("Chat"))
    type("b")
    fireEvent.click(screen.getByText("Factory task"))
    type("bu")
    await act(async () => {})
    expect(backend.announceThread).not.toHaveBeenCalled()

    fireEvent.click(screen.getByText("Agent"))
    await waitFor(() => expect(backend.announceThread).toHaveBeenCalledTimes(1))
    type("build it")
    await pickReviewer()
    await waitFor(() => expect(backend.announceThread).toHaveBeenCalledTimes(2))
    press("Send")
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledTimes(1))
    expect(backend.announceThread).toHaveBeenCalledTimes(2)
    expect(backend.createThread).toHaveBeenCalledWith(backend.announceThread.mock.lastCall![0])
    expect(screen.queryByText(/backend is away/)).toBeNull()
  })

  it("starts with the picked agent, whose own model the last used one does not override, also when sent before it was read", async () => {
    const agentDefaults = Promise.withResolvers<unknown>()
    const folderDefaults = { harness: "pi-bare", model: "anthropic/opus", thinking: null, modelPlace: "user" }
    backend.fetchThreadDefaults.mockImplementation((_cwd: string, agent: string | null) => agent ? agentDefaults.promise : Promise.resolve(folderDefaults))
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    await pickReviewer()
    type("review it")
    press("Send")
    await act(async () => {})
    expect(backend.createThread).not.toHaveBeenCalled()
    agentDefaults.resolve({ ...folderDefaults, modelPlace: "agent" })
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledWith({ cwd: "/w/repo", branch: "main", agent: "own:reviewer" }))
    expect(backend.fetchThreadDefaults).toHaveBeenLastCalledWith("/w/repo", "own:reviewer")
  })

  it("opens the sign-in at an agent's issue without picking the agent or closing the choice", async () => {
    await open("/m/new")
    press("Agent: Coding")
    fireEvent.click(await screen.findByRole("button", { name: "Sign in" }))
    fireEvent.click(await screen.findByText("Sign in to Notion"))
    expect(screen.getByRole("button", { name: /^Reviewer/ })).toHaveAttribute("aria-pressed", "false")
    expect(screen.getByRole("button", { name: "Agent: Coding" })).toBeInTheDocument()
  })

  it("starts a new thread when another agent is picked after a refused message", async () => {
    backend.sendToThread.mockRejectedValueOnce(new Error("engine is away"))
    backend.createThread.mockResolvedValueOnce({ threadId: "t1" }).mockResolvedValueOnce({ threadId: "t2" })
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await screen.findByText(/engine is away/)
    await pickReviewer()
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/m/thread?id=t2"))
    expect(backend.createThread).toHaveBeenLastCalledWith(expect.objectContaining({ agent: "own:reviewer" }))
  })

  it("sends no model where the project sets one, and no branch where none is offered", async () => {
    backend.fetchThreadDefaults.mockResolvedValue({ harness: "pi-bare", model: "anthropic/opus", thinking: null, modelPlace: "project" })
    backend.fetchThreadBranches.mockRejectedValue(new Error("no repository"))
    await open("/m/new")
    await screen.findByRole("button", { name: /Opus/ })
    type("build it")
    press("Send")
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledWith({ cwd: "/w/repo" }))
  })

  it("waits for the project's own model when sent before it was read", async () => {
    const defaults = Promise.withResolvers<unknown>()
    backend.fetchThreadDefaults.mockReturnValue(defaults.promise)
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await act(async () => {})
    expect(backend.createThread).not.toHaveBeenCalled()
    defaults.resolve({ harness: "pi-bare", model: "anthropic/opus", thinking: null, modelPlace: "project" })
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledWith({ cwd: "/w/repo", branch: "main" }))
  })

  it("hands a chat's first message with its files to the chat's screen", async () => {
    await open("/m/new")
    fireEvent.click(screen.getByText("Chat"))
    await waitFor(() => expect(screen.getByRole("button", { name: "Model: gpt" })).toBeEnabled())
    type("look at this")
    const file = new File(["x"], "notes.txt", { type: "text/plain" })
    fireEvent.change(screen.getByLabelText("Files to attach"), { target: { files: [file] } })
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalled())
    const historyFile = new URL(router.replace.mock.calls[0][0] as string, "http://localhost").searchParams.get("file")!
    expect(readDraft(chatDraftKey(historyFile))).toMatchObject({ text: "look at this", files: [file], model: LAST_MODEL, isSentOnOpen: true })
  })

  it("does not pull the user to a started session once the screen was left, and holds the kind while it starts", async () => {
    const sending = Promise.withResolvers<void>()
    backend.sendToThread.mockReturnValue(sending.promise)
    const view = await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await waitFor(() => expect(backend.sendToThread).toHaveBeenCalled())
    expect(screen.getByRole("button", { name: "Chat" })).toBeDisabled()
    view.unmount()
    await act(async () => sending.resolve())
    expect(router.replace).not.toHaveBeenCalled()
    await open("/m/new")
    expect(field().value).toBe("")
  })

  it("reads the models first when sent before they were read, so the user's last one is used", async () => {
    catalog.isRead = false
    catalog.load.mockResolvedValue(HARNESSES)
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledWith(expect.objectContaining({ model: expect.objectContaining({ model: "openai/gpt" }) })))
  })

  it("keeps a task's request until the factory has accepted it", async () => {
    const starting = Promise.withResolvers<void>()
    backend.startTask.mockReturnValueOnce(starting.promise)
    await open("/m/new")
    fireEvent.click(screen.getByText("Factory task"))
    await screen.findByRole("button", { name: "Repository: repo" })
    type("chore: tidy up")
    press("Send")
    await waitFor(() => expect(backend.startTask).toHaveBeenCalledTimes(1))
    expect(localStorage.getItem("mobile-draft:new")).toBe("chore: tidy up")
    expect(router.replace).not.toHaveBeenCalled()
    await act(async () => starting.reject(new Error("connection lost")))
    await screen.findByText(/connection lost/)
    expect(field().value).toBe("chore: tidy up")
    press("Send")
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/m/factory"))
    expect(field().value).toBe("")
  })

  it.each([
    ["is no commit subject", "tidy up\n\nfix: the sidebar"],
    ["is none any more once cut to a title", `fix: ${"x".repeat(80)}`],
    ["holds an ID of the factory", "fix: what plan-12 left open"],
  ])("starts no task and keeps the draft when the first line %s", async (_case, request) => {
    await open("/m/new")
    fireEvent.click(screen.getByText("Factory task"))
    await screen.findByRole("button", { name: "Repository: repo" })
    type(request)
    const image = new File(["x"], "sidebar.png", { type: "image/png" })
    fireEvent.change(screen.getByLabelText("Files to attach"), { target: { files: [image] } })
    press("Send")
    await screen.findByText(/To start, /)
    expect(field().value).toBe(request)
    expect(screen.getByRole("button", { name: "Remove sidebar.png" })).toBeInTheDocument()
    expect(backend.uploadFactoryImage).not.toHaveBeenCalled()
    expect(backend.startTask).not.toHaveBeenCalled()
  })

  it("starts a task titled with its first line when that is a commit subject", async () => {
    backend.startTask.mockResolvedValueOnce(undefined)
    await open("/m/new")
    fireEvent.click(screen.getByText("Factory task"))
    await screen.findByRole("button", { name: "Repository: repo" })
    type("fix(chat): keep the draft\n\nIt is lost on reload")
    press("Send")
    await waitFor(() => expect(backend.startTask).toHaveBeenCalledWith({
      repo: "/w/repo", title: "fix(chat): keep the draft", request: "fix(chat): keep the draft\n\nIt is lost on reload",
    }))
  })

  it("starts nothing when the project's own model cannot be read", async () => {
    backend.fetchThreadDefaults.mockRejectedValue(new Error("settings are away"))
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await screen.findByText(/settings are away/)
    expect(field().value).toBe("build it")
    expect(backend.createThread).not.toHaveBeenCalled()
  })

  it("starts although the defaults cannot be read when no last used model depends on them", async () => {
    setUserSetting("last_model", null)
    backend.fetchThreadDefaults.mockRejectedValue(new Error("no answer"))
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledWith({ cwd: "/w/repo", branch: "main" }))
  })

  it("starts on the model kept for new sessions, over the last used one", async () => {
    setUserSetting("launch_model", { harness: "pi-bare", model: "anthropic/opus", thinking: null })
    await open("/m/new")
    await screen.findByRole("button", { name: "Branch: main" })
    type("build it")
    press("Send")
    await waitFor(() => expect(backend.createThread).toHaveBeenCalledWith({ cwd: "/w/repo", model: { harness: "pi-bare", model: "anthropic/opus", thinking: null }, branch: "main" }))
  })

  it("says that the agent gets no worktree, until a branch with a setup of its own is picked", async () => {
    backend.fetchThreadBranches.mockResolvedValue({ current: null, branches: ["next"], no_worktree: "unconfigured" })
    await open("/m/new")
    expect(await screen.findByText(/^No worktree/)).toBeInTheDocument()
    press("Branch: none")
    fireEvent.click(await screen.findByRole("button", { name: "next" }))
    await waitFor(() => expect(screen.queryByText(/^No worktree/)).toBeNull())
  })

  it("goes on at the picked host with the kind, the project and the text", async () => {
    fetchHosts.mockResolvedValue([HERE, LAB, { ...LAB, name: "attic", address: "attic.ts.net", origin: null }])
    const assign = vi.fn()
    const realLocation = window.location
    await open("/m/new")
    type("fix a & b")
    await screen.findByRole("button", { name: "Host: desk" })
    vi.stubGlobal("location", { ...window.location, assign })
    press("Host: desk")
    expect(screen.getByRole("button", { name: /attic/ })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: /lab/ }))
    expect(assign).toHaveBeenCalledWith("https://lab.ts.net/m/new?kind=agent#handoff=1&repo=repo&text=fix+a+%26+b")
    vi.stubGlobal("location", realLocation)
  })

  it("opens a hand-over in the project of that name, and asks for one where this host lacks it", async () => {
    localStorage.setItem("mobile-new-folder", "/w/other")
    window.history.replaceState(null, "", "/m/new?kind=agent#handoff=1&repo=repo&text=from+afar")
    const view = render(<NewSession kind="agent" repo={null} text="" />)
    await screen.findByRole("button", { name: "Project: repo" })
    expect(field().value).toBe("from afar")
    expect(window.location.hash).toBe("")
    view.unmount()
    window.history.replaceState(null, "", "/m/new?kind=agent#handoff=1&repo=missing&text=from+afar")
    render(<NewSession kind="agent" repo={null} text="" />)
    await screen.findByRole("button", { name: "Project: none" })
    press("Send")
    await screen.findByText(/Pick a project first/)
    expect(backend.createThread).not.toHaveBeenCalled()
  })

  it("hands a chat's project over and opens it in the project of that name", async () => {
    fetchHosts.mockResolvedValue([HERE, LAB])
    const assign = vi.fn()
    const realLocation = window.location
    window.history.replaceState(null, "", "/m/new?kind=chat#handoff=1&repo=physics&text=why")
    render(<NewSession kind="chat" repo={null} text="" />)
    await screen.findByRole("button", { name: "Project: Physics" })
    expect(field().value).toBe("why")
    await screen.findByRole("button", { name: "Host: desk" })
    vi.stubGlobal("location", { ...window.location, assign })
    press("Host: desk")
    fireEvent.click(screen.getByRole("button", { name: /lab/ }))
    expect(assign).toHaveBeenCalledWith("https://lab.ts.net/m/new?kind=chat#handoff=1&repo=physics&text=why")
    vi.stubGlobal("location", realLocation)
  })
})
