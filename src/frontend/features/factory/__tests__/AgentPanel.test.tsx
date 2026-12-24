// Tests of the factory agent's panel (`AgentPanel`), alone and inside a task's view (`TaskView`), the only place it is mounted.
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { installClickHints } from "@gigachad/chat-ui/hints"
import { composerEditor, draftText, pressKey, sendText, typeInto } from "@/components/ui/__tests__/composerDriver"
import type { FactoryTask } from "@/lib/domain/factory"
import { factoryTask } from "./factoryTask"

const api = vi.hoisted(() => ({
  callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>(),
  uploadFactoryImage: vi.fn(async (image: File) => `/stored/${image.name}`),
  getFactoryTaskDiff: vi.fn(async () => ({ base: "abc", diff: "", files: [] })),
  getFactoryPreview: vi.fn(async () => null),
  fetchLegacySessionItems: vi.fn(async () => ({ items: [], complete: true })),
}))
/** The task the mocked task store answers, and how often its list was read again. */
const store = vi.hoisted(() => ({ task: undefined as FactoryTask | undefined, refreshes: 0 }))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/features/factory/useFactoryTasks", () => ({
  useFactoryTasks: () => ({ tasks: [], error: null, refresh: async () => { store.refreshes += 1 } }),
  useFactoryTask: () => store.task,
}))
vi.mock("@/features/factory/TaskSession", () => ({ TaskSession: () => <div data-testid="task-session" /> }))
vi.mock("@/features/editor/FilePanel", () => ({
  FilePanel: ({ label, children }: { label: string; children: ReactNode }) => <section aria-label={label}>{children}</section>,
}))

import { AgentPanel } from "@/features/factory/AgentPanel"
import { TaskView } from "@/features/factory/TaskView"

const MESSAGE_LABEL = "Message to the coder"

function renderPanel(canMessage = true, task = factoryTask("t1")) {
  const onSent = vi.fn()
  const entries = [{ at: "", kind: "coder", data: { text: "Added the toggle." } }] as const
  render(<AgentPanel task={task} entries={entries} timelineError="" canMessage={canMessage} onSent={onSent} onClose={vi.fn()} />)
  return { onSent, box: screen.queryByLabelText(MESSAGE_LABEL)! }
}

beforeEach(() => {
  api.callFactory.mockReset().mockResolvedValue({})
  // The composer fits its height to the text
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("AgentPanel", () => {
  it("shows the task's timeline above the message box", () => {
    renderPanel()
    expect(screen.getByText("Added the toggle.")).toBeTruthy()
  })

  it("sends a message to the core on Enter or Ctrl+Enter, a newline with Shift+Enter, and clears the box once sent", async () => {
    const { onSent, box } = renderPanel()
    typeInto(box, "Also")
    pressKey(box, "Enter", { shiftKey: true })
    pressKey(box, "Enter", { shiftKey: true })
    expect(draftText(box)).toBe("Also\n\n")
    expect(api.callFactory).not.toHaveBeenCalled()

    sendText(box, "Also the README")
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Also the README" }))
    await waitFor(() => expect(draftText(box)).toBe(""))
    expect(onSent).toHaveBeenCalledTimes(1)
  })

  it("sends a pasted image as a stored path with the message", async () => {
    const { box } = renderPanel()
    typeInto(box, "Like this")
    fireEvent.paste(box, { clipboardData: { files: [new File(["x"], "shot.png", { type: "image/png" })] } })
    expect(screen.getByText("shot.png")).toBeTruthy()

    pressKey(box, "Enter", { ctrlKey: true })

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Like this\n\nImages (open them with the read tool):\n- /stored/shot.png" }))
    await waitFor(() => expect(screen.queryByText("shot.png")).toBeNull())
  })

  it("keeps the text and shows the core's refusal", async () => {
    api.callFactory.mockRejectedValue(new Error("task t1 is merging, send the message when the merge has ended"))
    const { onSent, box } = renderPanel()
    sendText(box, "Wait")

    expect(await screen.findByRole("alert")).toHaveTextContent("task t1 is merging")
    expect(draftText(box)).toBe("Wait")
    expect(onSent).not.toHaveBeenCalled()
  })

  it("answers a coder's question with the message", async () => {
    const { box } = renderPanel(true, factoryTask("t1", { state: "waiting_answer", running: false, question: "Keep the flag?" }))
    sendText(box, "Drop it")

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Drop it" }))
  })

  it("disables the box while the task takes no message", () => {
    const { box } = renderPanel(false)
    expect(box).toHaveAttribute("aria-disabled", "true")
  })
})

describe("the agent composer in a task view", () => {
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
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
    api.callFactory.mockImplementation(async (action) => (action === "tasks.timeline" ? { entries: [], next: 0 } : {}))
  })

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
      expect(api.callFactory).not.toHaveBeenCalledWith("tasks.message", expect.anything())
    } finally {
      uninstallHints()
    }
  })

  it("sends the draft to the coder with Ctrl+Enter, clears it and reads the task again", async () => {
    render(<TaskView repo="/git/repo" taskId="t1" onBack={vi.fn()} />)
    const draft = composerEditor(MESSAGE_LABEL)

    sendText(draft, "Also the README")

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "Also the README" }))
    await waitFor(() => expect(draftText(draft)).toBe(""))
    expect(store.refreshes).toBe(1)
  })
})
