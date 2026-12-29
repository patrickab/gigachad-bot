// The chat branches the sidebar shows: reading them, moving a chat with its branches, and a refused merge.
import { createRef } from "react"
import { afterEach, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { BranchProvider, useBranches } from "@/features/navigation/BranchContext"
import { ChatBranchPreview } from "@/features/navigation/ChatBranchPreview"
import { TabManager, type TabManagerHandle } from "@/features/navigation/TabManager"
import { nextTab } from "@/features/navigation/tabs"
import { useResource } from "@/hooks/useResource"
import { ApiError, projectsResource, watchDocumentLists } from "@/lib/client"

const api = vi.hoisted(() => ({
  listChatHistories: vi.fn(async () => ({ files: ["b.json", "a.json"] })),
  fetchBranchMeta: vi.fn(async () => ({
    "a.json": { chat_id: "a", qa_count: 1, children: [{ chat_id: "b", branch_message_idx: 0 }] }, "b.json": { chat_id: "b", parent_id: "a" },
  })),
  mergeBranch: vi.fn(),
  moveHistoryItem: vi.fn(),
  listProjects: vi.fn(async () => []),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => undefined }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: () => {}, pending: () => false }) }))
vi.mock("@/lib/client/streams/changes", () => ({ subscribeToChanges: () => () => {}, syncCursorReady: async () => {} }))

afterEach(() => { vi.clearAllMocks() })

it("reads histories and branch metadata together, and a refresh reads the projects again", async () => {
  let branches: ReturnType<typeof useBranches> | undefined
  function Probe() {
    useResource("Projects", projectsResource)
    branches = useBranches()
    return null
  }
  const stop = watchDocumentLists()
  render(<BranchProvider onFileClick={() => {}}><Probe /></BranchProvider>)
  await waitFor(() => expect(branches?.historiesLoading).toBe(false))
  await waitFor(() => expect(projectsResource.get()).toEqual([]))
  expect(branches?.visibleRootFiles).toEqual(["a.json"])
  vi.clearAllMocks()

  await act(() => branches!.refreshAll())

  expect(api.listChatHistories).toHaveBeenCalledTimes(1)
  expect(api.fetchBranchMeta).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(api.listProjects).toHaveBeenCalledTimes(1))
  stop()
})

it("points the open tabs of a moved chat and its branches at the paths the answer names", async () => {
  api.moveHistoryItem.mockResolvedValue({ status: "ok", new_path: "proj/a.json", new_paths: { "a.json": "proj/a.json", "b.json": "proj/b-2.json" } })
  let branches: ReturnType<typeof useBranches> | undefined
  function Probe() {
    branches = useBranches()
    return null
  }
  const manager = createRef<TabManagerHandle>()
  render(<BranchProvider onFileClick={() => {}} onHistoriesMoved={(moves) => manager.current!.relocateHistories(moves)}>
    <Probe /><TabManager ref={manager}>{null}</TabManager>
  </BranchProvider>)
  act(() => {
    for (const historyFile of ["a.json", "b.json", "other.json"]) manager.current!.openTab({ ...nextTab(), historyFile })
  })

  await act(() => branches!.moveHistory("a.json", "proj"))

  const openedFiles = manager.current!.getTabs().flatMap(({ historyFile }) => historyFile ?? [])
  expect(openedFiles).toEqual(["proj/a.json", "proj/b-2.json", "other.json"])
})

it("says in the branch's row why its merge was refused", async () => {
  api.mergeBranch.mockRejectedValue(new ApiError("Parent has diverged past the branch point", 409))
  render(<BranchProvider onFileClick={() => {}}><ChatBranchPreview file="a.json" activeFile="a.json" activeQaIndex={null} /></BranchProvider>)

  fireEvent.click(await screen.findByRole("button", { name: "Merge b.json" }))

  expect(await screen.findByRole("alert")).toHaveTextContent("Parent has diverged past the branch point")
})
