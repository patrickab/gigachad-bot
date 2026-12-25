// The keyboard shortcuts of a tab's chat (useTabChat.ts).
import { afterEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import type { Message } from "@/lib/domain/types"
import { useTabChat } from "../useTabChat"

const { storedMessages, branches, undoDelete, enabledTools } = vi.hoisted(() => ({
  storedMessages: [{ role: "user", content: "Stored question" }, { role: "assistant", content: "Stored answer" }] satisfies Message[],
  branches: { refreshAll: async () => {}, createBranch: async () => ({ childFile: "child.json", chatId: "child" }) },
  undoDelete: { schedule: () => {}, pending: () => false },
  enabledTools: { enabledTools: [], toggleTool: () => {} },
}))

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  loadChatHistory: async () => ({
    messages: storedMessages, filename: "c1.json", chat_id: "c1", title: null, usage: null, parent_id: null, branch_message_idx: null, children: [], revision: "r1",
  }),
}))
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  useResourceOnMount: (await importOriginal<typeof import("@/hooks/useResource")>()).useResourceOnMount,
  useResource: () => undefined,
  useResourceState: () => ({ value: undefined, error: null }),
  useResourceFamily: () => ({}),
}))
vi.mock("@/features/navigation/BranchContext", () => ({ useBranchActions: () => branches }))
vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => undoDelete }))
vi.mock("@/features/chat/EnabledToolsContext", () => ({ useEnabledTools: () => enabledTools }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))

const noop = () => {}

const savedChatTab: TabContextValue = {
  tab: {
    id: "t1", chatId: "c1", historyFile: "c1.json", title: null,
    config: { ...DEFAULT_TAB_CONFIG, selectedModel: "m" }, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false,
  },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

afterEach(cleanup)

it("leaves the messages of a loaded chat as they are on Alt+R", async () => {
  const { result } = renderHook(() => useTabChat({ onOpenChat: noop, onOpenItem: noop }), {
    wrapper: ({ children }: { children: ReactNode }) => <TabContext.Provider value={savedChatTab}>{children}</TabContext.Provider>,
  })
  await waitFor(() => expect(result.current.chat.get().messages).toEqual(storedMessages))

  fireEvent.keyDown(window, { key: "r", altKey: true })

  expect(result.current.chat.get().messages).toEqual(storedMessages)
})
