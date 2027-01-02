// What the user typed for the factory survives closing its view and is gone once it was sent.
import { beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { composerEditor, draftText, pressKey, typeInto } from "@/components/ui/__tests__/composerDriver"
import type { Brainstorm } from "@/lib/domain/brainstorm"
import { RESOLVED_SETTINGS, factoryTask } from "./factoryTask"

const api = vi.hoisted(() => ({
  callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>(),
  uploadFactoryImage: vi.fn(async (image: File) => `/stored/${image.name}`),
}))
vi.mock("@/lib/client/api", () => api)

import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { AgentPanel } from "@/features/factory/AgentPanel"
import { NewTaskDialog } from "@/features/factory/NewTaskDialog"
import { DecideInbox } from "@/features/factory/panel/DecideInbox"
import type { DecisionItem } from "@/features/factory/panel/decideInbox"
import type { BrainstormData } from "@/features/factory/panel/useBrainstorm"

const REPO = "/git/repo"
const TITLE = "fix: keep the draft"
const TYPED = "Keep what I typed"

const addRecord = vi.fn(async () => {})

/** An inbox with the question `question-1`, a number every repository has. */
function inboxOf(repo: string) {
  const question = { id: "question-1", seq: 1, at: "2026-01-01T00:00:00Z", by: "user", title: "Which branch?", text: "" }
  const item: DecisionItem = {
    kind: "brainstormQuestion", id: "question:question-1", line: { question, answers: [], ideaIds: [] },
    title: question.title, context: "", at: question.at, text: "",
  }
  const brainstorm: BrainstormData = {
    brainstorm: { repo } as Brainstorm, readError: null, isReadOnly: false, isMissing: false,
    add: addRecord, edit: vi.fn(), purge: vi.fn(), stop: vi.fn(), loadPlan: vi.fn(),
  }
  return <DecideInbox items={[item]} brainstorm={brainstorm} expandedId={item.id} onToggle={vi.fn()} onOpenPlan={vi.fn()} />
}

const panelOf = (taskId: string) => (
  <FilePanelProvider>
    <AgentPanel task={factoryTask(taskId)} entries={[]} timelineError="" canMessage onSent={vi.fn()} onClose={vi.fn()} />
    <FilePanelSlot />
  </FilePanelProvider>
)

const field = (name: string) => screen.getByRole<HTMLTextAreaElement>("textbox", { name })
const typeField = (name: string, value: string) => fireEvent.change(field(name), { target: { value } })
const messageBox = () => composerEditor("Message to the coder")

interface DraftView {
  open: () => void
  openOther: () => void
  type: () => void
  typed: () => string[]
  send: () => void
  isSent: () => boolean
}

const VIEWS: [string, DraftView][] = [
  ["a new task", {
    open: () => render(<NewTaskDialog repo={REPO} open onClose={vi.fn()} />),
    openOther: () => render(<NewTaskDialog repo="/git/other" open onClose={vi.fn()} />),
    type: () => {
      typeField("Title", TITLE)
      typeField("Request", TYPED)
    },
    typed: () => [field("Title").value, field("Request").value],
    send: () => fireEvent.submit(field("Title")),
    isSent: () => api.callFactory.mock.calls.some(([action]) => action === "tasks.start"),
  }],
  ["a message to a coder", {
    open: () => render(panelOf("t1")),
    openOther: () => render(panelOf("t2")),
    type: () => typeInto(messageBox(), TYPED),
    typed: () => [draftText(messageBox())],
    send: () => pressKey(messageBox(), "Enter"),
    isSent: () => api.callFactory.mock.calls.some(([action]) => action === "tasks.message"),
  }],
  ["an answer to a question", {
    open: () => render(inboxOf(REPO)),
    openOther: () => render(inboxOf("/git/other")),
    type: () => typeField("Answer", TYPED),
    typed: () => [field("Answer").value],
    send: () => fireEvent.keyDown(field("Answer"), { key: "Enter" }),
    isSent: () => addRecord.mock.calls.length > 0,
  }],
]

beforeEach(() => {
  addRecord.mockClear()
  api.callFactory.mockReset().mockImplementation(async (action) => {
    if (action === "models.get") return { models: ["anthropic/claude-opus-5-5"] }
    if (action === "settings.get") return { stored: {}, resolved: RESOLVED_SETTINGS, defaults: RESOLVED_SETTINGS }
    if (action === "tasks.list") return { tasks: [] }
    return {}
  })
})

describe.each(VIEWS)("the text typed for %s", (_name, view) => {
  it("is back after its view was closed, there only, and gone once sent", async () => {
    view.open()
    const empty = view.typed()
    view.type()
    const typed = view.typed()
    expect(typed).not.toEqual(empty)
    cleanup()

    view.openOther()
    expect(view.typed()).toEqual(empty)
    cleanup()

    view.open()
    expect(view.typed()).toEqual(typed)
    await waitFor(() => {
      if (!view.isSent()) view.send()
      expect(view.isSent()).toBe(true)
    })
    await waitFor(() => expect(view.typed()).toEqual(empty))
    cleanup()

    view.open()
    expect(view.typed()).toEqual(empty)
  })
})

it("shows the message the phone keeps for the task in this browser", () => {
  localStorage.setItem("mobile-draft:task:t1", TYPED)
  render(panelOf("t1"))
  expect(draftText(messageBox())).toBe(TYPED)
})

it("keeps the message and its images when the send fails, also after the panel was closed", async () => {
  api.callFactory.mockRejectedValue(new Error("The factory is down"))
  render(panelOf("t1"))
  typeInto(messageBox(), TYPED)
  fireEvent.paste(messageBox(), { clipboardData: { files: [new File(["x"], "shot.png", { type: "image/png" })] } })
  pressKey(messageBox(), "Enter")
  await screen.findByText("The factory is down")
  cleanup()

  render(panelOf("t1"))
  expect(draftText(messageBox())).toBe(TYPED)
  fireEvent.click(screen.getByRole("button", { name: "Remove shot.png" }))
  expect(screen.queryByText("shot.png")).toBeNull()
})
