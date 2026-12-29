// Naming a new chat: its unsent text and comments, kept by the tab until then, go with it to its file.
import { act, renderHook } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import type { Tab } from "@/contexts/TabContext"
import { stageChip } from "@/features/conversation/composer/composerChips"
import { tabDraftKey } from "@/features/conversation/composer/useComposerDraft"
import type { ChatStore } from "../chatStore"
import { useChatPersistence } from "../useChatPersistence"

vi.mock("@/lib/client", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client")>(), saveChat: vi.fn(async () => {}) }))

it("moves the draft and comments of a new chat to its file when it is named", async () => {
  localStorage.setItem("gigachad:draft:tab:t1", "unsent")
  stageChip(tabDraftKey("t1", null, null), { label: "cite this", text: "cite this" })
  const setHistoryFile = vi.fn()
  const { result } = renderHook(() => useChatPersistence({
    tab: { id: "t1", chatId: "c1", historyFile: null, title: "" } as unknown as Tab,
    projectSlug: null,
    chat: { get: () => ({ messages: [], usage: { total_tokens: 0 } }) } as unknown as ChatStore,
    chatId: "c1", refreshAll: async () => {}, setHistoryFile, setTitle: () => {},
  }))
  await act(() => result.current.handleSaveSubmit("Frogs"))

  const key = tabDraftKey("t1", null, setHistoryFile.mock.calls[0][0] as string)
  expect(localStorage.getItem(`gigachad:draft:${key}`)).toBe("unsent")
  expect(localStorage.getItem(`gigachad:chips:${key}`)).toContain("cite this")
  const storedKeys = Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index))
  expect(storedKeys.filter((name) => name?.includes("tab:t1"))).toEqual([])
})
