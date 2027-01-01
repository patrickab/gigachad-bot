// Tests of every edit made in the factory's tree and pages: what is sent, and what a refusal or a re-read leaves on screen.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ApiError } from "@/lib/client"
import type { Brainstorm } from "@/lib/domain/brainstorm"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))

import { brainstormOf, graphNode, idea, plan, question, REF, specification } from "./brainstormBuilders"
import { BrainstormWithPage } from "./brainstormWithPage"

const BRAINSTORM = brainstormOf({
  idea: [idea("i1", { seq: 5, title: "Old", text: "first" })],
  plan: [plan("p1", { seq: 6, approved: "no" })],
  specification: [specification("s1", "p1", { seq: 8, title: "Spec", today: [], requirements: ["old"], constraints: [], from: ["p1"] })],
})
const REFUSAL = "stale edit\n- title: Old\n+ title: Other"

let refuseEdits = false

beforeEach(() => {
  refuseEdits = false
  localStorage.setItem(DEVICE_SETTINGS.factoryPlanGroups.key, JSON.stringify({ ideas: true, parked: true }))
  api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
    if (action === "brainstorm.get") return BRAINSTORM
    if (action === "brainstorm.call" && refuseEdits && params.op === "edit") throw new ApiError(REFUSAL, 409, "refused")
    if (action === "brainstorm.call") return {}
    throw new ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => { api.callFactory.mockReset() })

const sentCalls = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.call").map(([, params]) => params)
const card = (title: string) => within(screen.getByRole("group", { name: title }))
const waitsForYou = () => within(screen.getByRole("region", { name: "Waits for you" }))
const documentPage = (title: string) => within(screen.getByRole("article", { name: title }))
/** The page with its refusals, which stand above the document. */
const openPage = () => within(screen.getByTestId("page"))
const typeAndEnter = (label: string, text: string) => {
  const editor = screen.getByRole("textbox", { name: label })
  fireEvent.change(editor, { target: { value: text } })
  fireEvent.keyDown(editor, { key: "Enter" })
}

/** `BRAINSTORM` with fields of the idea and the specification overwritten, as another writer leaves them. */
function rewritten(idea: object, specification: object): Brainstorm {
  const { logs } = BRAINSTORM
  return {
    ...BRAINSTORM,
    logs: {
      ...logs,
      idea: { seq: 20, items: [{ ...logs.idea.items[0], ...idea }] },
      plan: { seq: 22, items: [{ ...logs.plan.items[0], seq: 22, approved: "yes" }] },
      specification: { seq: 21, items: [{ ...logs.specification.items[0], ...specification }] },
    },
  }
}

/** The plan waits for approval, so the tree lists it there alone. */
const openPlan = () => {
  if (waitsForYou().queryByRole("button", { name: "Open plan" }) === null) fireEvent.click(waitsForYou().getByRole("button", { name: /p1/ }))
  fireEvent.click(waitsForYou().getByRole("button", { name: "Open plan" }))
}
const openGoal = () => {
  openPlan()
  fireEvent.click(documentPage("p1").getByRole("button", { name: /Spec/, expanded: false }))
}
const approvePlan = () => {
  if (waitsForYou().queryByRole("button", { name: "Approve" }) === null) fireEvent.click(waitsForYou().getByRole("button", { name: /p1/ }))
  clickIn(waitsForYou(), "Approve")
}
const clickIn = (scope: ReturnType<typeof within>, button: string) => fireEvent.click(scope.getByRole("button", { name: button }))

// The three ways a record's text is edited. `reread` brings `sameField` or `otherField` under the open editor.
const EDITORS = [
  {
    way: "the rename", label: "Rename",
    open: () => clickIn(card("Old"), "Rename"),
    reopen: () => clickIn(card("Theirs"), "Rename"),
    reread: approvePlan,
    sameField: rewritten({ seq: 20, title: "Theirs" }, {}),
    otherField: rewritten({ seq: 20, text: "theirs" }, {}),
    edit: { record: "idea", id: "i1", data: { title: "mine" } },
    openedSeq: 5, currentSeq: 20,
  },
  {
    way: "a text field", label: "Text",
    open: () => {
      clickIn(card("Old"), "Old")
      clickIn(documentPage("Old"), "Text")
    },
    reopen: () => clickIn(documentPage("Old"), "Text"),
    reread: () => clickIn(card("Old"), "Park"),
    sameField: rewritten({ seq: 20, parked: "yes", text: "theirs" }, {}),
    otherField: rewritten({ seq: 20, parked: "yes" }, {}),
    edit: { record: "idea", id: "i1", data: { text: "mine" } },
    openedSeq: 5, currentSeq: 20,
  },
  {
    way: "a lines field", label: "What must hold",
    open: () => {
      openGoal()
      clickIn(documentPage("p1"), "Edit What must hold")
    },
    reopen: () => clickIn(documentPage("p1"), "Edit What must hold"),
    reread: approvePlan,
    sameField: rewritten({}, { seq: 21, requirements: ["theirs"] }),
    otherField: rewritten({}, { seq: 21, today: ["theirs"] }),
    edit: { record: "specification", id: "s1", data: { requirements: ["mine"] } },
    openedSeq: 8, currentSeq: 21,
  },
]

/** Opens the editor, types "mine" and lets a re-read bring `newer` under it. */
async function typeUnderReread({ open, label, reread }: (typeof EDITORS)[number], newer: Brainstorm) {
  render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
  await screen.findByText("Old")
  open()
  fireEvent.change(screen.getByRole("textbox", { name: label }), { target: { value: "mine" } })
  api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
    if (action === "brainstorm.get") return newer
    if (refuseEdits && params.op === "edit") throw new ApiError(REFUSAL, 409, "refused")
    return {}
  })
  reread()
  // The newer answer has the plan approved, which then waits under "Next"
  await screen.findByRole("group", { name: "p1" })
}

const pressEnter = (label: string) => fireEvent.keyDown(screen.getByRole("textbox", { name: label }), { key: "Enter" })

describe("FactoryBrainstorm editors open across a re-read", () => {
  it.each(EDITORS)("sends the opening seq while $way holds a newer text", async (editor) => {
    const { label, reopen, sameField, edit, openedSeq, currentSeq } = editor
    await typeUnderReread(editor, sameField)
    refuseEdits = true
    const sentSeqs = () => sentCalls().filter(({ data }) => Object.values(data).join() === "mine").map((call) => call.based_on_seq)
    const isIdle = () => expect(screen.getByRole("textbox", { name: label }).getAttribute("aria-busy")).toBe("false")

    pressEnter(label)
    expect((await screen.findByRole("alert")).textContent).toBe(REFUSAL)
    await waitFor(isIdle)
    expect(screen.getByRole<HTMLInputElement>("textbox", { name: label }).value).toBe("mine")
    expect(sentCalls()).toContainEqual(expect.objectContaining({ ...edit, based_on_seq: openedSeq }))
    pressEnter(label)
    await waitFor(() => expect(sentSeqs()).toEqual([openedSeq, openedSeq]))
    await waitFor(isIdle)

    fireEvent.keyDown(screen.getByRole("textbox", { name: label }), { key: "Escape" })
    reopen()
    typeAndEnter(label, "mine")
    await waitFor(() => expect(sentSeqs()).toEqual([openedSeq, openedSeq, currentSeq]))
  })

  it.each(EDITORS)("sends the current seq when only another field than $way's changed", async (editor) => {
    const { label, otherField, edit, currentSeq } = editor
    await typeUnderReread(editor, otherField)

    pressEnter(label)

    await waitFor(() => expect(screen.queryByRole("textbox", { name: label })).toBeNull())
    expect(sentCalls()).toContainEqual(expect.objectContaining({ ...edit, based_on_seq: currentSeq }))
  })
})

describe("FactoryBrainstorm edits", () => {
  it("renames, edits a text with a reason, deletes, approves and renames a plan with one plan edit", async () => {
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")

    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Rename" }), { target: { value: "New" } })
    typeAndEnter("Reason", "clearer")
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "idea", op: "edit", id: "i1", based_on_seq: 5, data: { title: "New" }, reason: "clearer" },
    ))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    openGoal()
    fireEvent.click(documentPage("p1").getByRole("button", { name: "Edit What must hold" }))
    fireEvent.change(screen.getByRole("textbox", { name: "What must hold" }), { target: { value: "a\n\n b " } })
    typeAndEnter("Reason", "sharper")
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "specification", op: "edit", id: "s1", based_on_seq: 8, data: { requirements: ["a", "b"] }, reason: "sharper" },
    )))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "What must hold" })).toBeNull())

    fireEvent.click(documentPage("p1").getByRole("button", { name: "Approve" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { approved: "yes" } },
    )))

    fireEvent.click(documentPage("p1").getAllByRole("button", { name: "Rename" })[0])
    typeAndEnter("Rename", "q")
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining({ record: "plan", op: "edit", id: "p1", data: { plan_name: "q" } })))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())
    expect(sentCalls()).not.toContainEqual(expect.objectContaining({ record: "specification", data: { plan_name: "q" } }))

    fireEvent.click(card("Old").getAllByRole("button", { name: "Delete" })[0])
    await waitFor(() => expect(sentCalls()).toContainEqual({ repo: REF.repo, record: "idea", op: "purge", id: "i1" }))

    openPlan()
    fireEvent.click(documentPage("p1").getAllByRole("button", { name: "Delete" })[1])
    await waitFor(() => expect(sentCalls()).toContainEqual({ repo: REF.repo, record: "specification", op: "purge", id: "s1" }))
  })

  it("removes a deleted card on click, before the factory answers, and brings it back with the message when refused", async () => {
    const purge = Promise.withResolvers<never>()
    api.callFactory.mockImplementation((action: string) => action === "brainstorm.get"
      ? Promise.resolve(BRAINSTORM)
      : purge.promise)
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")

    fireEvent.click(card("Old").getAllByRole("button", { name: "Delete" })[0])
    expect(screen.queryByRole("group", { name: "Old" })).toBeNull()

    purge.reject(new Error("not allowed"))
    await screen.findByRole("group", { name: "Old" })
    expect((await card("Old").findByRole("alert")).textContent).toBe("not allowed")
  })

  it("shows a refused call's message inside its card until dismissed, across a re-read", async () => {
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")
    refuseEdits = true
    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    typeAndEnter("Rename", "Other")
    expect((await card("Old").findByRole("alert")).textContent).toBe(REFUSAL)
    expect(screen.getAllByRole("alert")).toHaveLength(1)

    const readCount = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
    const readsBefore = readCount()
    openPlan()
    fireEvent.click(documentPage("p1").getAllByRole("button", { name: "Delete" })[1])
    await waitFor(() => expect(readCount()).toBeGreaterThan(readsBefore))
    expect(card("Old").getByRole("alert").textContent).toBe(REFUSAL)
    expect(openPage().queryByRole("alert")).toBeNull()

    fireEvent.click(card("Old").getByRole("button", { name: "Dismiss" }))
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("renames in the document as the card does, and shows a refused edit there until dismissed", async () => {
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")
    openGoal()
    const page = documentPage("p1")

    fireEvent.click(page.getAllByRole("button", { name: "Rename" })[1])
    fireEvent.change(screen.getByRole("textbox", { name: "Rename" }), { target: { value: "Spec 2" } })
    typeAndEnter("Reason", "clearer")
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "specification", op: "edit", id: "s1", based_on_seq: 8, data: { title: "Spec 2" }, reason: "clearer" },
    ))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    refuseEdits = true
    fireEvent.click(page.getByRole("button", { name: /Spec/, expanded: false }))
    fireEvent.click(page.getByRole("button", { name: "Edit What must hold" }))
    fireEvent.change(screen.getByRole("textbox", { name: "What must hold" }), { target: { value: "new" } })
    typeAndEnter("Reason", "sharper")
    expect((await openPage().findByRole("alert")).textContent).toBe(REFUSAL)
    expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "specification", op: "edit", id: "s1", data: { requirements: ["new"] }, reason: "sharper" },
    ))

    fireEvent.click(openPage().getByRole("button", { name: "Dismiss" }))
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("a refused edit of one specification never reaches another specification", async () => {
    const [specification] = BRAINSTORM.logs.specification.items
    const other = { ...specification, id: "s2", seq: 9, title: "Other spec", requirements: ["other"] }
    const brainstorm: Brainstorm = {
      ...BRAINSTORM,
      logs: { ...BRAINSTORM.logs, specification: { seq: 9, items: [specification, other] } },
      graph: { ...BRAINSTORM.graph, nodes: [...BRAINSTORM.graph.nodes, graphNode("specification", "s2", ["p1"])] },
    }
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return brainstorm
      throw new ApiError(REFUSAL, 409, "refused")
    })
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")
    openGoal()
    fireEvent.click(documentPage("p1").getByRole("button", { name: "Edit What must hold" }))
    typeAndEnter("What must hold", "typed for Spec")
    await openPage().findByRole("alert")

    fireEvent.click(documentPage("p1").getByRole("button", { name: /Other spec/, expanded: false }))
    const strayEditor = screen.queryByRole("textbox", { name: "What must hold" })
    if (strayEditor !== null) fireEvent.keyDown(strayEditor, { key: "Enter" })
    expect(new Set(sentCalls().map((params) => params.id))).toEqual(new Set(["s1"]))
    expect(documentPage("p1").getByText("other")).toBeTruthy()
  })

  it.each([
    { parked: "no" as const, section: "Ideas", button: "Park", sent: "yes" },
    { parked: "yes" as const, section: "Parked", button: "Unpark", sent: "no" },
  ])("$button sends the idea's parked flag as an edit", async ({ parked, section, button, sent }) => {
    const idea = { ...BRAINSTORM.logs.idea.items[0], parked }
    const brainstorm = { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, idea: { seq: 5, items: [idea] } } }
    api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? brainstorm : {}))
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    const group = within(await screen.findByRole("region", { name: section }))

    fireEvent.click(group.getByRole("button", { name: button }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "idea", op: "edit", id: "i1", based_on_seq: 5, data: { parked: sent } },
    ))
  })

  const renderWithPlan = async (changes: Partial<Brainstorm["logs"]["plan"]["items"][number]>) => {
    const plan = { ...BRAINSTORM.logs.plan.items[0], ...changes }
    const brainstorm = { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, plan: { seq: 6, items: [plan] } } }
    api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? brainstorm : {}))
    render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
    fireEvent.click(await screen.findByRole("button", { name: /^p1|plan to approve/ }))
    if (screen.queryByRole("article") === null) openPlan()
    return documentPage("p1")
  }

  it.each([
    { architect: "no" as const, sent: "yes" },
    { architect: "yes" as const, sent: "no" },
  ])("the architect switch of an unapproved plan sends architect $sent", async ({ architect, sent }) => {
    const planCard = await renderWithPlan({ architect })
    expect(planCard.getByRole("button", { name: "Approve" })).toBeTruthy()
    fireEvent.click(planCard.getByRole("switch", { name: "architect" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { architect: sent } },
    ))
  })

  it("an approved, not started plan fixes the switch and withdraws its approval", async () => {
    const planCard = await renderWithPlan({ approved: "yes", architect: "yes" })
    expect((planCard.getByRole("switch", { name: "architect" }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(planCard.getByRole("button", { name: "Withdraw approval" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { approved: "no" } },
    ))
  })

  it("a started plan shows no approval controls", async () => {
    const planCard = await renderWithPlan({ approved: "yes", factory_plans: ["repo/p1"] })
    expect(planCard.queryByRole("switch", { name: "architect" })).toBeNull()
    expect(planCard.queryByRole("button", { name: /^(Approve|Withdraw approval)$/ })).toBeNull()
  })

  describe("answering an open question", () => {
    const QUESTION = question("q1", ["i1"], { seq: 3, title: "Which?", text: "" })
    const withQuestion: Brainstorm = {
      ...BRAINSTORM,
      logs: { ...BRAINSTORM.logs, question: { seq: 3, items: [QUESTION] } },
      graph: { ...BRAINSTORM.graph, nodes: [...BRAINSTORM.graph.nodes, graphNode("question", "q1", ["i1"])] },
    }
    const renderQuestion = async (refusal: string | null = null) => {
      api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
        if (action === "brainstorm.get") return withQuestion
        if (refusal !== null && params.op === "add") throw new ApiError(refusal, 409, "refused")
        return {}
      })
      render(<BrainstormWithPage brainstormRef={REF} origin="session-1" />)
      fireEvent.click(await screen.findByRole("button", { name: /Which\?/ }))
      return waitsForYou().getByRole("textbox", { name: "Answer" }) as HTMLTextAreaElement
    }
    const addCalls = () => sentCalls().filter((params) => params.op === "add")

    it("Enter records the answer as a decision from the question and its ideas, then clears the field", async () => {
      const answer = await renderQuestion()
      fireEvent.change(answer, { target: { value: "\n  Yes, this one \nbecause\n it fits \n" } })
      fireEvent.keyDown(answer, { key: "Enter" })
      await waitFor(() => expect(addCalls()).toEqual([{
        repo: REF.repo, record: "decision", op: "add", data: { title: "Yes, this one", text: "because\n it fits", from: ["q1", "i1"] },
      }]))
      await waitFor(() => expect(answer.value).toBe(""))
    })

    it("Shift+Enter, Esc, blur and a blank answer send nothing; Esc clears the draft and blur keeps it", async () => {
      const answer = await renderQuestion()
      fireEvent.change(answer, { target: { value: "draft" } })
      fireEvent.keyDown(answer, { key: "Enter", shiftKey: true })
      fireEvent.blur(answer)
      expect(answer.value).toBe("draft")
      fireEvent.keyDown(answer, { key: "Escape" })
      expect(answer.value).toBe("")
      fireEvent.change(answer, { target: { value: " \n  " } })
      fireEvent.keyDown(answer, { key: "Enter" })
      expect(addCalls()).toEqual([])
    })

    it("a refused answer keeps the draft and shows the message in its Decide row", async () => {
      const answer = await renderQuestion("no such question")
      fireEvent.change(answer, { target: { value: "Yes" } })
      fireEvent.keyDown(answer, { key: "Enter" })
      expect((await waitsForYou().findByRole("alert")).textContent).toBe("no such question")
      expect(card("Old").queryByRole("alert")).toBeNull()
      expect(answer.value).toBe("Yes")
    })
  })
})
