// What the phone screens offer a login without host access, whose agent, factory and workbench requests are refused.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { backendConfigResource } from "@/lib/client"
import { FolderScreen } from "../files/FileBrowser"
import { NewSession } from "../new/NewSession"
import { SessionsScreen } from "../sessions/SessionsScreen"
import { WorkbenchTabs } from "../workbench/WorkbenchTabs"
import { CANVASES_HREF, diskFileHref } from "../routes"

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn(), back: vi.fn() }), usePathname: () => "/m/sessions" }))

const CHAT = { historyFile: "notes/c1.json", projectSlug: null, title: "Holiday plans", updatedAt: "2026-01-01T00:00:00Z" }
const TREE = { enabled: true, tree: [{ name: "repo", path: "/repo", mount: "/repo", type: "root", children: [{ name: "notes.md", path: "/repo/notes.md", type: "file" }] }] }

const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } })

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const { pathname } = new URL(input instanceof Request ? input.url : String(input), "http://localhost")
  if (pathname.endsWith("/chat-histories/all")) return json({ chats: [CHAT] })
  if (pathname.endsWith("/chat-histories/search")) return json({ hits: [{ ...CHAT, matches: [] }] })
  if (pathname.endsWith("/fileroots/tree")) return json(TREE)
  if (pathname.endsWith("/api/projects")) return json({ projects: [] })
  return json({ detail: "No host access" }, 403)
}

beforeAll(() => {
  stubFakeSocket()
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

// The test setup forgets the shared reads after each test
beforeEach(() => {
  backendConfigResource.set({ host_access: false } as Parameters<typeof backendConfigResource.set>[0])
})

describe("phone screens without host access", () => {
  it("offer neither the factory nor the workbench documents", () => {
    render(<><SessionsScreen /><WorkbenchTabs current={CANVASES_HREF} /></>)
    expect(screen.queryByRole("link", { name: "Factory" })).toBeNull()
    expect(screen.queryByRole("link", { name: "Documents" })).toBeNull()
    expect(screen.getByRole("link", { name: "Workbench" }).getAttribute("href")).toBe(CANVASES_HREF)
  })

  it("list and search chats without the refusals of agent sessions", async () => {
    render(<SessionsScreen />)
    await screen.findByText(CHAT.title)
    fireEvent.change(screen.getByRole("searchbox", { name: "Search sessions" }), { target: { value: "holiday" } })
    await waitFor(() => expect(screen.queryByText("Searching…")).toBeNull())
    expect(screen.getByText(CHAT.title)).toBeTruthy()
    expect(screen.queryByText(/No host access/)).toBeNull()
    expect(screen.queryByRole("tab", { name: "Agents" })).toBeNull()
  })

  it("begin a chat even when an agent session is asked for", () => {
    render(<NewSession kind="agent" repo={null} text="" />)
    expect(screen.getByText("What's on your mind?")).toBeTruthy()
    expect(screen.queryByText("Factory task")).toBeNull()
  })

  it("open a document in the file view and offer no agent beside it", async () => {
    render(<FolderScreen path="/repo" />)
    const row = await screen.findByRole("link", { name: /notes\.md/ })
    expect(row.getAttribute("href")).toBe(diskFileHref("/repo/notes.md"))
    expect(screen.queryByRole("link", { name: "New session here" })).toBeNull()
  })
})
