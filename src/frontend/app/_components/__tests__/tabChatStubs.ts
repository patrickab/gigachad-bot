// What the tests of a tab's chat share: stubbed contexts and backend reads as `vi.mock` factories, and a stored chat.
// Load it in `vi.hoisted`; it imports none of the modules it stubs.
import { vi } from "vitest"
import { unreadResources } from "@/__tests__/unreadResources"
import type { ChatHistory } from "@/lib/domain/histories"
import type { Message } from "@/lib/domain/types"

type ImportOriginal = <Module>() => Promise<Module>

// Stable values, as the real contexts give them: a new one on every render would re-render what is counted
export const branches = {
  refreshAll: async () => {},
  createBranch: vi.fn(async (_historyFile: string, _pairIndex: number) => ({ childFile: "child.json", chatId: "child" })),
}
export const undoDelete = {
  schedule: vi.fn((_key: string, _label: string, _run: () => Promise<void>, _onUndo: () => void) => {}),
  pending: () => false,
}
const settings = { ocrModel: "" }
const neovimSetting = { available: false, enabled: false, setPreferred: () => {} }

/** For `@/features/navigation/BranchContext`. */
export const branchContext = () => ({ useBranchActions: () => branches })

/** For `@/contexts/UndoDeleteContext`. */
export const undoDeleteContext = () => ({ useUndoDelete: () => undoDelete })

/** For `@/contexts/SettingsContext`. */
export const settingsContext = async (importOriginal: ImportOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => settings,
  useNeovimSetting: () => neovimSetting,
})

/** For `@/hooks/useResource`: no read answers. */
export const resourceHooks = async (importOriginal: ImportOriginal) =>
  unreadResources(await importOriginal<typeof import("@/hooks/useResource")>())

/** The chat "c1" as the backend stores it, without a branch. */
export function storedChat(messages: Message[], overrides: Partial<ChatHistory> = {}): ChatHistory {
  return {
    messages, filename: "c1.json", chat_id: "c1", title: null, usage: null,
    parent_id: null, branch_message_idx: null, children: [], revision: "r1", ...overrides,
  }
}
