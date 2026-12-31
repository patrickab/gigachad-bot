// Deleting a chat from the desktop: what happens to the unsent drafts of the chat and its branches.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { appendComposerDraft, composerDraftText, forgetComposerDraft, tabDraftKey } from "@/features/conversation/composer/useComposerDraft"
import { BranchProvider } from "@/features/navigation/BranchContext"
import { useDeleteChat } from "@/features/navigation/useDeleteChat"

const api = vi.hoisted(() => ({
  listChatHistories: vi.fn(async () => ({ files: [] })),
  fetchBranchMeta: vi.fn(async () => ({})),
  cascadeDelete: vi.fn(),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))

const PAST_UNDO_MS = 7000
const DELETED_FILES = ["proj/chat.json", "proj/branch.json"]
const draftKeys = [...DELETED_FILES, "proj/other.json"].map((historyFile) => tabDraftKey("tab", "proj", historyFile))
const drafts = () => draftKeys.map(composerDraftText)

function DeleteButton() {
  const deleteChat = useDeleteChat()
  return <button onClick={() => deleteChat(DELETED_FILES[0])}>Delete chat</button>
}

function deleteChat() {
  render(<UndoDeleteProvider><BranchProvider onFileClick={() => {}}><DeleteButton /></BranchProvider></UndoDeleteProvider>)
  fireEvent.click(screen.getByRole("button", { name: "Delete chat" }))
}

const passUndoTime = () => act(() => vi.advanceTimersByTimeAsync(PAST_UNDO_MS))

beforeEach(() => {
  vi.useFakeTimers()
  api.cascadeDelete.mockResolvedValue({ deleted: DELETED_FILES })
  draftKeys.forEach((key) => appendComposerDraft(key, "unsent"))
})

afterEach(() => {
  draftKeys.forEach(forgetComposerDraft)
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe("deleting a chat", () => {
  it("drops the drafts of the chat and its branches once the time to undo has passed", async () => {
    deleteChat()
    expect(drafts()).toEqual(["unsent", "unsent", "unsent"])

    await passUndoTime()

    expect(drafts()).toEqual(["", "", "unsent"])
  })

  it("keeps the draft of an undone deletion", async () => {
    deleteChat()
    fireEvent.click(screen.getByRole("button", { name: "Undo" }))

    await passUndoTime()

    expect(api.cascadeDelete).not.toHaveBeenCalled()
    expect(drafts()).toEqual(["unsent", "unsent", "unsent"])
  })

  it("keeps the draft of a failed deletion", async () => {
    api.cascadeDelete.mockRejectedValue(new Error("Engine unavailable"))
    deleteChat()

    await passUndoTime()

    expect(screen.getByText(/Engine unavailable/)).toBeInTheDocument()
    expect(drafts()).toEqual(["unsent", "unsent", "unsent"])
  })
})
