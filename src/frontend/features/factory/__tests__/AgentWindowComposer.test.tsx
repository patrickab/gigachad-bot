// Regression tests of the factory agent's composer (`AgentPanel`) where it runs: inside a task's view (`TaskView`).
// No floating agent window holds a composer (`AgentWindow` shows an overview or a transcript), so this is its only mount.
// Keys typed in the draft stay there (the app's click hints do not take them) and Ctrl+Enter sends the draft to the core.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, render, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import { composerEditor, draftText, pressKey, sendText, typeInto } from "@/components/ui/__tests__/composerDriver"
import type { FactoryTask } from "@/lib/domain/factory"
import { factoryTask } from "./factoryTask"

const core = vi.hoisted(() => ({ message: vi.fn<(id: string, text: string) => Promise<unknown>>() }))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    if (action === "tasks.message") return core.message(params.id as string, params.text as string)
    if (action === "tasks.timeline") return { entries: [], next: 0 }
    throw new Error(`unexpected ${action}`)
  }),
  getFactoryTaskDiff: vi.fn(async () => ({ base: "abc", diff: "", files: [] })),
  getFactoryPreview: vi.fn(async () => null),
  fetchLegacySessionItems: vi.fn(async () => ({ items: [], complete: true })),
  uploadFactoryImage: vi.fn(async (image: File) => `/stored/${image.name}`),
}))
/** The task the mocked task store answers, and how often its list was read again. */
const store = vi.hoisted(() => ({ task: undefined as FactoryTask | undefined, refreshes: 0 }))

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/factory/useFactoryTasks", () => ({
  useFactoryTasks: () => ({ tasks: [], error: null, refresh: async () => { store.refreshes += 1 } }),
  useFactoryTask: () => store.task,
}))
vi.mock("@/features/factory/TaskSession", () => ({ TaskSession: () => <div data-testid="task-session" /> }))
vi.mock("@/features/editor/FilePanel", () => ({
  FilePanel: ({ label, children }: { label: string; children: ReactNode }) => <section aria-label={label}>{children}</section>,
}))

import { TaskView } from "@/features/factory/TaskView"

const MESSAGE_LABEL = "Message to the coder"

// jsdom lacks `isContentEditable`, which every shortcut's text-field check reads; browsers set it on the editor's content
beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, "isContentEditable", {
    configurable: true,
    get(this: HTMLElement) { return this.closest("[contenteditable='true']") !== null },
  })
})
afterAll(() => { Reflect.deleteProperty(HTMLElement.prototype, "isContentEditable") })

beforeEach(() => {
  store.task = factoryTask("t1", { title: "Fix the header" })
  store.refreshes = 0
  core.message.mockReset().mockResolvedValue({})
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
    removeItem: (key: string) => { stored.delete(key) },
  })
  // The composer fits its height to the text
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("the agent composer in a task view", () => {
  it("keeps typed keys in the draft: Shift+Enter adds a line, the click hints' f is left to the editor", () => {
    const uninstallHints = installClickHints()
    try {
      render(<TaskView repo="/git/repo" taskId="t1" onBack={vi.fn()} />)
      const draft = composerEditor(MESSAGE_LABEL)
      draft.focus()
      typeInto(draft, "Also")

      const isLeftToTheEditor = pressKey(draft, "f")
      pressKey(draft, "Enter", { shiftKey: true })

      expect(isLeftToTheEditor).toBe(true)
      expect(document.querySelector(".gc-hints")).toBeNull()
      expect(draftText(draft)).toBe("Also\n")
      expect(draft).toHaveFocus()
      expect(core.message).not.toHaveBeenCalled()
    } finally {
      uninstallHints()
    }
  })

  it("sends the draft to the coder with Ctrl+Enter, clears it and reads the task again", async () => {
    render(<TaskView repo="/git/repo" taskId="t1" onBack={vi.fn()} />)
    const draft = composerEditor(MESSAGE_LABEL)

    sendText(draft, "Also the README")

    await waitFor(() => expect(core.message).toHaveBeenCalledWith("t1", "Also the README"))
    await waitFor(() => expect(draftText(draft)).toBe(""))
    expect(store.refreshes).toBe(1)
  })
})
