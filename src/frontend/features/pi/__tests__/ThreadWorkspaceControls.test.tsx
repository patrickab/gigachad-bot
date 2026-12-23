// Tests of a thread's workspace controls in the composer row (ThreadWorkspaceControls) over the workspace's states, with the API faked:
// what each state offers (Diff, Review, Merge, nothing), what its details show, the reason of a refused Merge, and the rename of the branch.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { ApiError, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

const api = vi.hoisted(() => ({ readThreadWorkspace: vi.fn(), reviewThreadWorkspace: vi.fn(), landThreadWorkspace: vi.fn(), renameThreadWorkspace: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))

import { ThreadWorkspaceControls } from "../ThreadWorkspaceControls"

const OPEN: ThreadWorkspace = {
  id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
  state: "open", behind: 0, conflict: null, last_land: null, review: null,
}

let threadCount = 0

/** Render the controls of a fresh thread whose workspace reads as `workspace`; the visible state once read. */
async function renderControls(workspace: ThreadWorkspace | null, onDiff = () => {}) {
  threadCount += 1
  const state: ThreadWorkspaceState = { workspace, preview: null }
  api.readThreadWorkspace.mockResolvedValue(state)
  const threadId = `t${threadCount}`
  const view = render(<ThreadWorkspaceControls threadId={threadId} onDiff={onDiff} />)
  await vi.waitFor(() => expect(threadWorkspaceResource(threadId).get()).toEqual(state))
  if (workspace) await screen.findByRole("button", { name: /^Workspace / })
  return view
}

const actionNames = () => screen.queryAllByRole("button").map((button) => button.textContent).filter((name) => name === "Diff" || name === "Review" || name === "Merge")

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
    { name: "open", workspace: OPEN, label: "open", actions: ["Diff", "Review", "Merge"], details: ["ws/session → master"] },
    { name: "open and behind", workspace: { ...OPEN, behind: 3 }, label: "3 behind", actions: ["Diff", "Review", "Merge"], details: ["3 commits behind master"] },
    {
      name: "conflict", workspace: { ...OPEN, state: "conflict", conflict: { files: ["src/a.py", "src/b.ts"], target: "master" } },
      label: "conflict", actions: ["Diff", "Merge"], details: ["src/a.py", "src/b.ts"],
    },
    { name: "reviewing", workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [] } }, label: "reviewing", actions: ["Diff"], details: ["Review running…"] },
    { name: "landing", workspace: { ...OPEN, state: "landing" }, label: "merging", actions: ["Diff"], details: ["Merging into master…"] },
    {
      name: "done review", workspace: { ...OPEN, review: { state: "done", verdict: "changes", findings: ["Missing test", "Typo in header"] } },
      label: "changes requested", actions: ["Diff", "Review", "Merge"], details: ["Review: changes requested", "Missing test", "Typo in header"],
    },
    {
      name: "failed landing", workspace: { ...OPEN, last_land: { ok: false, commit: null, reason: "gates", detail: "pytest: 2 failed" } },
      label: "merge failed", actions: ["Diff", "Review", "Merge"], details: ["Merge failed: the gates failed", "pytest: 2 failed"],
    },
    {
      name: "landed", workspace: { ...OPEN, state: "landed", path: null, last_land: { ok: true, commit: "abc1234def", reason: null, detail: null } },
      label: "merged", actions: [], details: ["Merged as abc1234"],
    },
    { name: "released", workspace: { ...OPEN, state: "released", path: null }, label: "released", actions: [], details: ["The workspace was released."] },
  ])("$name shows $label and offers $actions", async ({ workspace, label, actions, details }) => {
    await renderControls(workspace)
    expect(screen.getByRole("button", { name: `Workspace ws/session: ${label}` })).toBeInTheDocument()
    expect(actionNames()).toEqual([])
    openDetails()
    const shownDetails = await screen.findByRole("dialog", { name: "Workspace" })
    expect(actionNames()).toEqual(actions)
    for (const text of details) expect(shownDetails).toHaveTextContent(text)
  })

  it("shows the route's message when Merge is refused", async () => {
    api.landThreadWorkspace.mockRejectedValue(new ApiError("Landing already in flight", 409, "refused"))
    await renderControls(OPEN)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Merge" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Merge refused: Landing already in flight")
  })

  it("shows the answered state once Review is accepted", async () => {
    api.reviewThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, state: "reviewing", review: { state: "running", verdict: null, findings: [] } }, preview: null })
    await renderControls(OPEN)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Review" }))
    expect(await screen.findByRole("button", { name: "Workspace ws/session: reviewing" })).toBeInTheDocument()
    expect(actionNames()).toEqual(["Diff"])
  })

  it("shows only the branch icon, the state in its label and details", async () => {
    await renderControls({ ...OPEN, behind: 23 })
    const trigger = screen.getByRole("button", { name: "Workspace ws/session: 23 behind" })
    expect(trigger).toHaveTextContent("")
    openDetails()
    expect(await screen.findByRole("dialog", { name: "Workspace" })).toHaveTextContent("23 commits behind master")
  })

  it("asks for the diff on Diff", async () => {
    const onDiff = vi.fn()
    await renderControls(OPEN, onDiff)
    openDetails()
    fireEvent.click(await screen.findByRole("button", { name: "Diff" }))
    expect(onDiff).toHaveBeenCalledOnce()
  })

  it("renames the branch on a double-click, Enter saving the new name", async () => {
    api.renameThreadWorkspace.mockResolvedValue({ workspace: { ...OPEN, branch: "fix/form" }, preview: null })
    await renderControls(OPEN)
    openDetails()
    fireEvent.doubleClick(await screen.findByText("ws/session"))
    const field = screen.getByRole("textbox", { name: "Branch name" })
    field.textContent = " fix/form "
    fireEvent.keyDown(field, { key: "Enter" })
    expect(await screen.findByRole("button", { name: "Workspace fix/form: open" })).toBeInTheDocument()
    expect(api.renameThreadWorkspace).toHaveBeenCalledExactlyOnceWith(expect.any(String), "fix/form")
  })

  it("keeps the branch on Escape", async () => {
    await renderControls(OPEN)
    openDetails()
    fireEvent.doubleClick(await screen.findByText("ws/session"))
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Branch name" }), { key: "Escape" })
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
    expect(api.renameThreadWorkspace).not.toHaveBeenCalled()
  })
})
