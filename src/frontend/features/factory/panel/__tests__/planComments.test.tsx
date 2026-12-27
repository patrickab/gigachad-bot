// Ask and Comment on the text of a plan's document: what the chat beside it is told, per tab, and where it is not offered.
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { clearComments, commentsFor } from "@/components/content/passages/commentStore"
import { commentsMessage } from "@/components/content/passages/passage"
import { narrowBrainstorm, type Brainstorm } from "@/lib/domain/brainstorm"
import { BrainstormDocument, type PlanDiscussion } from "../BrainstormDocument"
import type { OverviewActions } from "../BrainstormCards"
import { documentOf, OVERVIEW_TAB } from "../brainstormDocument"
import { brainstormOverview } from "../brainstormOverview"

const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const none = { seq: 1, items: [] }
const BRAINSTORM: Brainstorm = {
  ...SAMPLE,
  logs: {
    ...SAMPLE.logs, idea: none, question: none, decision: none, point: none, feedback: none,
    plan: { seq: 1, items: [{ ...SAMPLE.logs.plan.items[0], id: "plan-1", plan_name: "faster-start", approved: "no", factory_plans: [], from: [] }] },
    specification: {
      seq: 1,
      items: [{
        ...SAMPLE.logs.specification.items[0], id: "specification-2", plan_name: "faster-start", title: "Lazy panels",
        today: ["Every panel loads at once"], requirements: ["Panels load when opened"], constraints: [], from: [],
      }],
    },
  },
  graph: {
    ...SAMPLE.graph,
    nodes: ([["plan", "plan-1", "faster-start", []], ["specification", "specification-2", "Lazy panels", ["plan-1"]]] as const)
      .map(([kind, id, title, from]) => ({ ...SAMPLE.graph.nodes[0], kind, id, title, state: null, status: "open" as const, needsOwner: false, from: [...from] })),
  },
}
const DISCUSSION: PlanDiscussion = { recipient: "chat-1", renderAsk: ({ passage, isHidden }) => <p hidden={isHidden}>Asking about: {passage.text}</p> }

function show(tab: string, discussion: PlanDiscussion | null = DISCUSSION) {
  const document = documentOf(brainstormOverview(BRAINSTORM), "plan-1")!
  const view = (isShown: boolean) => <BrainstormDocument document={document} tab={tab} onSelectTab={() => {}} refusal={null} onDismissRefusal={() => {}}
    actions={{ brainstorm: { brainstorm: BRAINSTORM } } as OverviewActions} discussion={discussion} isShown={isShown} />
  const { rerender } = render(view(true))
  return { setShown: (isShown: boolean) => rerender(view(isShown)) }
}

function select(text: string) {
  const shown = within(screen.getByRole("article")).getByText(text)
  window.getSelection()!.selectAllChildren(shown)
  fireEvent(document, new Event("selectionchange"))
  fireEvent.pointerUp(shown)
}

beforeEach(() => {
  Range.prototype.getBoundingClientRect = () => new DOMRect()
  Range.prototype.getClientRects = () => [] as unknown as DOMRectList
})
afterEach(() => {
  window.getSelection()?.removeAllRanges()
  cleanup()
  clearComments("chat-1")
  Reflect.deleteProperty(Range.prototype, "getBoundingClientRect")
  Reflect.deleteProperty(Range.prototype, "getClientRects")
})

describe("comments on a plan", () => {
  it("leaves a comment on a specification with the chat, naming the record its agent can look up", () => {
    show("specification-2")
    select("Panels load when opened")
    fireEvent.click(screen.getByRole("button", { name: "Comment on selection" }))
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Within 200 ms" } })
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Enter" })

    const message = commentsMessage(commentsFor("chat-1"))
    expect(message).toContain('Comments on the specification "Lazy panels" (specification-2) of the plan "faster-start":')
    expect(message).toContain("Panels load when opened")
    expect(message).toContain("Within 200 ms")
  })

  it("answers a question at the passage", () => {
    show("specification-2")
    select("Every panel loads at once")
    fireEvent.click(screen.getByRole("button", { name: "Ask about selection" }))
    expect(screen.getByText(/^Asking about: .*Every panel loads at once$/)).toBeInTheDocument()
  })

  it("hides an open question with the panel and brings it back", () => {
    const { setShown } = show("specification-2")
    select("Every panel loads at once")
    fireEvent.click(screen.getByRole("button", { name: "Ask about selection" }))
    setShown(false)
    expect(screen.getByText(/^Asking about:/)).not.toBeVisible()
    setShown(true)
    expect(screen.getByText(/^Asking about:/)).toBeVisible()
  })

  it("offers neither without a chat beside it", () => {
    show("specification-2", null)
    select("Panels load when opened")
    expect(screen.queryByRole("button", { name: "Comment on selection" })).toBeNull()
  })

  it("names the plan itself on its overview", () => {
    show(OVERVIEW_TAB)
    select("faster-start")
    fireEvent.click(screen.getByRole("button", { name: "Comment on selection" }))
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Rename it" } })
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Enter" })
    expect(commentsMessage(commentsFor("chat-1"))).toContain('Comments on the plan "faster-start" (plan-1):')
  })
})
