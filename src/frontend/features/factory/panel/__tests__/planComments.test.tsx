// Tests of commenting on and asking about a passage of a plan's document.
import { beforeEach, describe, expect, it } from "vitest"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { clearComments, commentsFor } from "@/components/content/passages/commentStore"
import { commentsMessage } from "@/components/content/passages/passage"
import { BrainstormDocument, type PlanDiscussion } from "../BrainstormDocument"
import type { OverviewActions } from "../BrainstormRecords"
import { documentOf } from "../brainstormDocument"
import { brainstormOverview } from "../brainstormOverview"
import { brainstormOf, plan, specification } from "./brainstormBuilders"

const BRAINSTORM = brainstormOf({
  plan: [plan("plan-1", { plan_name: "faster-start", approved: "no" })],
  specification: [specification("specification-2", "faster-start", {
    title: "Lazy panels", today: ["Every panel loads at once"], requirements: ["Panels load when opened"], constraints: [],
  })],
})
const DISCUSSION: PlanDiscussion = { recipient: "chat-1", renderAsk: ({ passage, isHidden }) => <p hidden={isHidden}>Asking about: {passage.text}</p> }

const TREE_WORK = { work: { nodes: [] }, nodeById: new Map(), factsById: new Map() }

/** The plan's page with its goal unfolded. */
function show(discussion: PlanDiscussion | null = DISCUSSION) {
  const document = documentOf(brainstormOverview(BRAINSTORM), "plan-1")!
  const view = (isShown: boolean) => <BrainstormDocument document={document} repo="/git/repo" goals={[]} treeWork={TREE_WORK} state={null} more={null}
    actions={{ brainstorm: { brainstorm: BRAINSTORM } } as OverviewActions} discussion={discussion} isShown={isShown} />
  const { rerender } = render(view(true))
  fireEvent.click(screen.getByRole("button", { name: /Lazy panels/, expanded: false }))
  return { setShown: (isShown: boolean) => rerender(view(isShown)) }
}

function select(text: string) {
  const shown = within(screen.getByRole("article")).getByText(text)
  window.getSelection()!.selectAllChildren(shown)
  fireEvent(document, new Event("selectionchange"))
  fireEvent.pointerUp(shown)
}

beforeEach(() => {
  window.getSelection()?.removeAllRanges()
  clearComments("chat-1")
})

describe("comments on a plan", () => {
  it("leaves a comment on a specification with the chat, naming the record its agent can look up", () => {
    show()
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
    show()
    select("Every panel loads at once")
    fireEvent.click(screen.getByRole("button", { name: "Ask about selection" }))
    expect(screen.getByText(/^Asking about: .*Every panel loads at once$/)).toBeInTheDocument()
  })

  it("hides an open question with the panel and brings it back", () => {
    const { setShown } = show()
    select("Every panel loads at once")
    fireEvent.click(screen.getByRole("button", { name: "Ask about selection" }))
    setShown(false)
    expect(screen.getByText(/^Asking about:/)).not.toBeVisible()
    setShown(true)
    expect(screen.getByText(/^Asking about:/)).toBeVisible()
  })

  it("offers neither without a chat beside it", () => {
    show(null)
    select("Panels load when opened")
    expect(screen.queryByRole("button", { name: "Comment on selection" })).toBeNull()
  })

  it("names the plan itself on its overview", () => {
    show()
    select("faster-start")
    fireEvent.click(screen.getByRole("button", { name: "Comment on selection" }))
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Rename it" } })
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Enter" })
    expect(commentsMessage(commentsFor("chat-1"))).toContain('Comments on the plan "faster-start" (plan-1):')
  })
})
