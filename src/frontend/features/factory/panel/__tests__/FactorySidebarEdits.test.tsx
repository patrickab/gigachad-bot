// Tests of the Brainstorm tab's edits through the list and the document, each asserted through the `brainstorm.call` it sends:
// rename, texts with a reason, delete, park, the plan approval controls (architect switch, Approve / Withdraw approval),
// answering an open question in the Decide inbox, a refusal shown on its own card, document or Decide row, and a refused
// edit staying out of the other specifications' tabs.
import { useRef, type ComponentProps } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { narrowBrainstorm, type Brainstorm, type BrainstormGraphNode, type BrainstormRef } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), ApiError }
})

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))

import { FactoryBrainstorm } from "../FactorySidebar"

/** The brainstorm in a scrolling element, as the factory panel shows it. */
function ScrolledBrainstorm(props: Omit<ComponentProps<typeof FactoryBrainstorm>, "scrollerRef">) {
  const scrollerRef = useRef<HTMLDivElement>(null)
  return <div ref={scrollerRef} className="overflow-y-auto"><FactoryBrainstorm {...props} scrollerRef={scrollerRef} /></div>
}

const storedEntries = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => storedEntries.get(key) ?? null,
  setItem: (key: string, value: string) => { storedEntries.set(key, value) },
  removeItem: (key: string) => { storedEntries.delete(key) },
})

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
// The published `brainstorm.get` sample, each item and node with the fields its case is about overridden.
const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const [SAMPLE_IDEA] = SAMPLE.logs.idea.items
const [SAMPLE_PLAN] = SAMPLE.logs.plan.items
const [SAMPLE_SPECIFICATION] = SAMPLE.logs.specification.items
const node = (kind: BrainstormGraphNode["kind"], id: string, title: string, from: string[] = []): BrainstormGraphNode =>
  ({ ...SAMPLE.graph.nodes[0], kind, id, title, state: null, status: "decided", needsOwner: false, from, missing: [] })
const BRAINSTORM: Brainstorm = {
  ...SAMPLE, ...REF,
  logs: {
    ...SAMPLE.logs,
    idea: { seq: 5, items: [{ ...SAMPLE_IDEA, id: "i1", seq: 5, title: "Old", text: "", parked: "no", from: [] }] },
    question: { seq: 0, items: [] },
    decision: { seq: 0, items: [] },
    plan: { seq: 6, items: [{ ...SAMPLE_PLAN, id: "p1", seq: 6, plan_name: "p1", approved: "no", architect: "no", factory_plans: [], from: [] }] },
    specification: {
      seq: 8,
      items: [{ ...SAMPLE_SPECIFICATION, id: "s1", seq: 8, plan_name: "p1", title: "Spec", repo: "", today: [], requirements: ["old"], constraints: [], from: ["p1"] }],
    },
  },
  graph: {
    nodes: [node("idea", "i1", "Old"), node("plan", "p1", "p1"), node("specification", "s1", "Spec", ["p1"])],
    roots: ["i1", "p1"],
  },
}
const REFUSAL = "stale edit\n- title: Old\n+ title: Other"

let refuseEdits = false

beforeEach(() => {
  refuseEdits = false
  storedEntries.clear()
  api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
    if (action === "brainstorm.get") return BRAINSTORM
    if (action === "brainstorm.call" && refuseEdits && params.op === "edit") throw new api.ApiError(REFUSAL, 409, "refused")
    if (action === "brainstorm.call") return {}
    throw new api.ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
})

const sentCalls = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.call").map(([, params]) => params)
const card = (title: string) => within(screen.getByRole("group", { name: title }))
const decide = () => within(screen.getByRole("region", { name: "Decide" }))
const documentPage = (title: string) => within(screen.getByRole("article", { name: title }))
const backToList = () => fireEvent.click(screen.getByRole("button", { name: "Back to the list" }))
const typeAndEnter = (label: string, text: string) => {
  const editor = screen.getByRole("textbox", { name: label })
  fireEvent.change(editor, { target: { value: text } })
  fireEvent.keyDown(editor, { key: "Enter" })
}

describe("FactoryBrainstorm edits", () => {
  it("renames, edits a text with a reason, deletes, approves and renames a plan with one plan edit", async () => {
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")

    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Rename" }), { target: { value: "New" } })
    typeAndEnter("Reason", "clearer")
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "idea", op: "edit", id: "i1", based_on_seq: 5, data: { title: "New" }, reason: "clearer" },
    ))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    fireEvent.click(card("p1").getByRole("link", { name: "Spec" }))
    fireEvent.click(documentPage("p1").getByRole("button", { name: "Edit What must hold" }))
    fireEvent.change(screen.getByRole("textbox", { name: "What must hold" }), { target: { value: "a\n\n b " } })
    typeAndEnter("Reason", "sharper")
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "specification", op: "edit", id: "s1", based_on_seq: 8, data: { requirements: ["a", "b"] }, reason: "sharper" },
    )))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "What must hold" })).toBeNull())
    backToList()

    fireEvent.click(card("p1").getByRole("button", { name: "Approve" }))
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "plan", op: "edit", id: "p1", based_on_seq: 6, data: { approved: "yes" } },
    )))

    fireEvent.click(card("p1").getAllByRole("button", { name: "Rename" })[0])
    typeAndEnter("Rename", "q")
    await waitFor(() => expect(sentCalls()).toContainEqual(expect.objectContaining({ record: "plan", op: "edit", id: "p1", data: { plan_name: "q" } })))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())
    expect(sentCalls()).not.toContainEqual(expect.objectContaining({ record: "specification", data: { plan_name: "q" } }))

    fireEvent.click(card("Old").getAllByRole("button", { name: "Delete" })[0])
    await waitFor(() => expect(sentCalls()).toContainEqual({ repo: REF.repo, record: "idea", op: "purge", id: "i1" }))

    fireEvent.click(card("p1").getByRole("link", { name: "Spec" }))
    fireEvent.click(documentPage("p1").getAllByRole("button", { name: "Delete" })[1])
    await waitFor(() => expect(sentCalls()).toContainEqual({ repo: REF.repo, record: "specification", op: "purge", id: "s1" }))
    backToList()
  })

  it("removes a deleted card on click, before the factory answers, and brings it back with the message when refused", async () => {
    let refuse = (_cause: Error) => {}
    api.callFactory.mockImplementation((action: string) => action === "brainstorm.get"
      ? Promise.resolve(BRAINSTORM)
      : new Promise((_resolve, reject) => { refuse = reject }))
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")

    fireEvent.click(card("Old").getAllByRole("button", { name: "Delete" })[0])
    expect(screen.queryByRole("group", { name: "Old" })).toBeNull()

    refuse(new Error("not allowed"))
    await screen.findByRole("group", { name: "Old" })
    expect((await card("Old").findByRole("alert")).textContent).toBe("not allowed")
  })

  it("shows a refused call's message inside its card until dismissed, across a re-read", async () => {
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")
    refuseEdits = true
    fireEvent.click(card("Old").getByRole("button", { name: "Rename" }))
    typeAndEnter("Rename", "Other")
    expect((await card("Old").findByRole("alert")).textContent).toBe(REFUSAL)
    expect(screen.getAllByRole("alert")).toHaveLength(1)

    const readCount = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
    const readsBefore = readCount()
    fireEvent.click(card("p1").getByRole("link", { name: "Spec" }))
    fireEvent.click(documentPage("p1").getAllByRole("button", { name: "Delete" })[1])
    await waitFor(() => expect(readCount()).toBeGreaterThan(readsBefore))
    backToList()
    expect(card("Old").getByRole("alert").textContent).toBe(REFUSAL)
    expect(card("p1").queryByRole("alert")).toBeNull()

    fireEvent.click(card("Old").getByRole("button", { name: "Dismiss" }))
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("renames in the document as the card does, and shows a refused edit there until dismissed", async () => {
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")
    fireEvent.click(card("p1").getByRole("link", { name: "Spec" }))
    const page = documentPage("p1")

    fireEvent.click(page.getAllByRole("button", { name: "Rename" })[1])
    fireEvent.change(screen.getByRole("textbox", { name: "Rename" }), { target: { value: "Spec 2" } })
    typeAndEnter("Reason", "clearer")
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "specification", op: "edit", id: "s1", based_on_seq: 8, data: { title: "Spec 2" }, reason: "clearer" },
    ))
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Rename" })).toBeNull())

    refuseEdits = true
    fireEvent.click(page.getByRole("button", { name: "Edit What must hold" }))
    fireEvent.change(screen.getByRole("textbox", { name: "What must hold" }), { target: { value: "new" } })
    typeAndEnter("Reason", "sharper")
    expect((await documentPage("p1").findByRole("alert")).textContent).toBe(REFUSAL)
    expect(sentCalls()).toContainEqual(expect.objectContaining(
      { record: "specification", op: "edit", id: "s1", data: { requirements: ["new"] }, reason: "sharper" },
    ))

    fireEvent.click(documentPage("p1").getByRole("button", { name: "Dismiss" }))
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("a refused edit of one specification never reaches the specification of another tab", async () => {
    const [specification] = BRAINSTORM.logs.specification.items
    const other = { ...specification, id: "s2", seq: 9, title: "Other spec", requirements: ["other"] }
    const brainstorm: Brainstorm = {
      ...BRAINSTORM,
      logs: { ...BRAINSTORM.logs, specification: { seq: 9, items: [specification, other] } },
      graph: { ...BRAINSTORM.graph, nodes: [...BRAINSTORM.graph.nodes, node("specification", "s2", "Other spec", ["p1"])] },
    }
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return brainstorm
      throw new api.ApiError(REFUSAL, 409, "refused")
    })
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    await screen.findByText("Old")
    fireEvent.click(card("p1").getByRole("link", { name: "Spec" }))
    fireEvent.click(documentPage("p1").getByRole("button", { name: "Edit What must hold" }))
    typeAndEnter("What must hold", "typed for Spec")
    await documentPage("p1").findByRole("alert")

    fireEvent.click(documentPage("p1").getByRole("tab", { name: "Other spec" }))
    const strayEditor = screen.queryByRole("textbox", { name: "What must hold" })
    if (strayEditor !== null) fireEvent.keyDown(strayEditor, { key: "Enter" })
    expect(sentCalls().map((params) => params.id)).toEqual(["s1"])
    expect(strayEditor).toBeNull()
    expect(documentPage("p1").getByText("other")).toBeTruthy()
  })

  it.each([
    { parked: "no" as const, section: "Ideas 1", button: "Park", sent: "yes" },
    { parked: "yes" as const, section: "Parked 1", button: "Unpark", sent: "no" },
  ])("$button sends the idea's parked flag as an edit", async ({ parked, section, button, sent }) => {
    const idea = { ...BRAINSTORM.logs.idea.items[0], parked }
    const brainstorm = { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, idea: { seq: 5, items: [idea] } } }
    api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? brainstorm : {}))
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    const sectionToggle = await screen.findByRole("button", { name: section })
    if (sectionToggle.getAttribute("aria-expanded") === "false") fireEvent.click(sectionToggle)

    fireEvent.click(card("Old").getByRole("button", { name: button }))
    await waitFor(() => expect(sentCalls()).toContainEqual(
      { repo: REF.repo, record: "idea", op: "edit", id: "i1", based_on_seq: 5, data: { parked: sent } },
    ))
  })

  const renderWithPlan = async (changes: Partial<Brainstorm["logs"]["plan"]["items"][number]>) => {
    const plan = { ...BRAINSTORM.logs.plan.items[0], ...changes }
    const brainstorm = { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, plan: { seq: 6, items: [plan] } } }
    api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? brainstorm : {}))
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    return within(await screen.findByRole("group", { name: "p1" }))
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
    const QUESTION = { ...SAMPLE.logs.question.items[0], id: "q1", seq: 3, title: "Which?", text: "", from: ["i1"] }
    const withQuestion: Brainstorm = {
      ...BRAINSTORM,
      logs: { ...BRAINSTORM.logs, question: { seq: 3, items: [QUESTION] } },
      graph: { ...BRAINSTORM.graph, nodes: [...BRAINSTORM.graph.nodes, node("question", "q1", "Which?", ["i1"])] },
    }
    const renderQuestion = async (refusal: string | null = null) => {
      api.callFactory.mockImplementation(async (action: string, params: { op?: string }) => {
        if (action === "brainstorm.get") return withQuestion
        if (refusal !== null && params.op === "add") throw new api.ApiError(refusal, 409, "refused")
        return {}
      })
      render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
      fireEvent.click(await screen.findByRole("button", { name: /Which\?/ }))
      return decide().getByRole("textbox", { name: "Answer" }) as HTMLTextAreaElement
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
      expect((await decide().findByRole("alert")).textContent).toBe("no such question")
      expect(card("Old").queryByRole("alert")).toBeNull()
      expect(answer.value).toBe("Yes")
    })
  })
})

describe("an answer that leaves texts and ended plans out", () => {
  type Details = { version: number; plans: object; texts: Record<string, { seq: number; fields: object }> }
  const [SPECIFICATION] = BRAINSTORM.logs.specification.items
  const IDEA_WITHOUT_TEXT = { ...BRAINSTORM.logs.idea.items[0], text: undefined }
  const slimAnswer = (seq: number) => ({
    ...BRAINSTORM, settledPlans: {},
    logs: {
      ...BRAINSTORM.logs,
      idea: { seq: 5, items: [IDEA_WITHOUT_TEXT] },
      specification: { seq, items: [{ ...SPECIFICATION, seq, today: undefined, requirements: undefined, constraints: undefined }] },
    },
  })
  const textsOf = (seq: number, requirement: string): Details => ({
    version: 1, plans: {},
    texts: { i1: { seq: 5, fields: { text: "Why" } }, s1: { seq, fields: { today: ["now"], requirements: [requirement], constraints: [] } } },
  })
  /** The factory's answers; each `brainstorm.details` waits until the test answers it. A repository per test: its texts outlive the view. */
  const renderSlim = (repo: string) => {
    const factory = { seq: 8, detailRequests: [] as PromiseWithResolvers<Details>[] }
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return slimAnswer(factory.seq)
      if (action === "brainstorm.call") return {}
      if (action !== "brainstorm.details") throw new api.ApiError("unknown", 404, "not_found")
      const request = Promise.withResolvers<Details>()
      factory.detailRequests.push(request)
      return request.promise
    })
    render(<ScrolledBrainstorm brainstormRef={{ repo, store: `${repo}/brainstorm` }} origin="session-1" />)
    return factory
  }

  it("cannot be edited where a text is not loaded, and does not show it as empty", async () => {
    const { detailRequests } = renderSlim("/git/unloaded-texts")
    fireEvent.click(await screen.findByRole("link", { name: "Spec" }))
    const page = documentPage("p1")
    expect(page.getAllByRole("status").map((status) => status.getAttribute("aria-label")))
      .toEqual(["Loading Today", "Loading What must hold", "Loading Limits"])
    expect(page.queryByText("None")).toBeNull()
    expect(page.queryByRole("button", { name: /^Edit / })).toBeNull()
    backToList()
    fireEvent.click(card("Old").getByRole("button", { name: "Old" }))
    expect(documentPage("Old").getByRole("status", { name: "Loading Text" })).toBeInTheDocument()
    expect(documentPage("Old").queryByRole("button", { name: "Text" })).toBeNull()

    detailRequests[0].resolve(textsOf(8, "stored"))
    expect(await documentPage("Old").findByRole("button", { name: "Text" })).toHaveTextContent("Why")
  })

  it.each([
    { change: "typed", savedRecords: ["plan", "specification"] },
    { change: "stored", savedRecords: ["plan"] },
  ])("keeps an open editor holding \"$change\" while a newer text loads, and saves only what was changed", async ({ change, savedRecords }) => {
    const factory = renderSlim(`/git/open-editor-${change}`)
    fireEvent.click(await screen.findByRole("link", { name: "Spec" }))
    await waitFor(() => expect(factory.detailRequests).toHaveLength(1))
    factory.detailRequests[0].resolve(textsOf(8, "stored"))
    fireEvent.click(await documentPage("p1").findByRole("button", { name: "Edit What must hold" }))
    const editor = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "What must hold" })
    fireEvent.change(editor(), { target: { value: change } })

    factory.seq = 9
    fireEvent.click(documentPage("p1").getByRole("button", { name: "Approve" }))
    await documentPage("p1").findByRole("status", { name: "Loading Limits" })
    expect(editor().value).toBe(change)

    fireEvent.keyDown(editor(), { key: "Enter" })
    await documentPage("p1").findByRole("status", { name: "Loading What must hold" })
    expect(sentCalls().map(({ record }) => record)).toEqual(savedRecords)
  })
})
