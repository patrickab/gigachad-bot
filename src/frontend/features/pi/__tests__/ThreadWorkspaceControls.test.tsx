// Tests of a thread's workspace controls in the top bar (ThreadWorkspaceControls) over the workspace's states, with the API faked:
// what each state offers (Review, Merge, nothing), what its details show, and the reason of a refused Merge.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { ApiError, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), reviewThreadWorkspace: vi.fn(), landThreadWorkspace: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))

import { ThreadWorkspaceControls } from "../ThreadWorkspaceControls"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null,
}

let threadCount = 0

/** Render the controls of a fresh thread whose workspace reads as `workspace`; the visible state once read. */
async function renderControls(workspace: ThreadWorkspace | null) {
  threadCount += 1
  const state: ThreadWorkspaceState = { workspace, preview: null }
  api.readThreadWorkspace.mockResolvedValue(state)
  const threadId = `t${threadCount}`
  const view = render(<ThreadWorkspaceControls threadId={threadId} />)
  await vi.waitFor(() => expect(threadWorkspaceResource(threadId).get()).toEqual(state))
  if (workspace) await screen.findByRole("button", { name: /^Workspace / })
  return view
}

const actionNames = () => screen.queryAllByRole("button").map((button) => button.textContent).filter((name) => name === "Review" || name === "Merge")

const openDetails = () => fireEvent.click(screen.getByRole("button", { name: /^Workspace / }))

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe("ThreadWorkspaceControls", () => {
  it("renders nothing for a thread without a workspace", async () => {
    const { container } = await renderControls(null)
    expect(container).toBeEmptyDOMElement()
  })

  it.each<{ name: string; workspace: ThreadWorkspace; label: string; actions: string[]; details: string[] }>([
    { name: "open", workspace: OPEN, label: "open", actions: ["Review", "Merge"], details: ["ws/session → master"] },
    { name: "open and behind", workspace: { ...OPEN, behind: 3 }, label: "3 behind", actions: ["Review", "Merge"], details: ["3 commits behind master"] },
    {
      name: "conflict", workspace: { ...OPEN, state: "conflict", conflict: { files: ["src/a.py", "src/b.ts"], target: "master" } },
      label: "conflict", actions: ["Merge"], details: ["src/a.py", "src/b.ts"],
    },
    { name: "reviewing", workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [] } }, label: "reviewing", actions: [], details: ["Review running…"] },
    { name: "landing", workspace: { ...OPEN, state: "landing" }, label: "merging", actions: [], details: ["Merging into master…"] },
    {
      name: "done review", workspace: { ...OPEN, review: { state: "done", verdict: "changes", findings: ["Missing test", "Typo in header"] } },
      label: "changes requested", actions: ["Review", "Merge"], details: ["Review: changes requested", "Missing test", "Typo in header"],
    },
    {
      name: "failed landing", workspace: { ...OPEN, last_land: { ok: false, commit: null, reason: "gates", detail: "pytest: 2 failed" } },
      label: "merge failed", actions: ["Review", "Merge"], details: ["Merge failed: the gates failed", "pytest: 2 failed"],
    },
    {
      name: "landed", workspace: { ...OPEN, state: "landed", path: null, last_land: { ok: true, commit: "abc1234def", reason: null, detail: null } },
      label: "merged", actions: [], details: ["Merged as abc1234"],
    },
    { name: "released", workspace: { ...OPEN, state: "released", path: null }, label: "released", actions: [], details: ["The workspace was released."] },
  ])("$name shows $label and offers $actions", async ({ workspace, label, actions, details }) => {
    await renderControls(workspace)
    expect(screen.getByRole("button", { name: `Workspace ws/session: ${label}` })).toBeInTheDocument()
    expect(actionNames()).toEqual(actions)
    openDetails()
    const shownDetails = await screen.findByRole("dialog", { name: "Workspace" })
    for (const text of details) expect(shownDetails).toHaveTextContent(text)
  })

  it("shows the route's message when Merge is refused", async () => {
    api.landThreadWorkspace.mockRejectedValue(new ApiError("Landing already in flight", 409, "refused"))
    await renderControls(OPEN)
    fireEvent.click(screen.getByRole("button", { name: "Merge" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Merge refused: Landing already in flight")
  })

  it("shows the answered state once Review is accepted", async () => {
    api.reviewThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [] } }, preview: null })
    await renderControls(OPEN)
    fireEvent.click(screen.getByRole("button", { name: "Review" }))
    expect(await screen.findByRole("button", { name: "Workspace ws/session: reviewing" })).toBeInTheDocument()
    expect(actionNames()).toEqual([])
  })
})
