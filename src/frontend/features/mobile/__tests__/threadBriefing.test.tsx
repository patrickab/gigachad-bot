// The briefing on the phone: what it shows of a session's report, and that a picked option becomes a line of the draft.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { resetResources } from "@/lib/client"
import { forgetDraft, readDraft, threadDraftKey, updateDraft } from "../drafts"
import { ThreadBriefing } from "../thread/ThreadBriefing"

const AT = "2026-01-02T10:00:00Z"
const DECISION = { code: "D1", question: "Ship it?", background: "Tests pass.", options: ["Now", "Next week"], recommendation: "Now, it is ready", about: "", askedAt: AT, answer: "", answeredAt: null, topic: "" }
const LOG = { entries: [{ at: AT, status: "Built", done: "", answeredAt: null, topic: "" }], decisions: [DECISION], topics: [] }
const BRIEFINGS = { t1: { at: AT, status: "Built", answeredAt: null, openDecisions: 1 } }
const rejection = vi.hoisted(() => ({ finish: () => {} }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({
  ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve(BRIEFINGS), fetchSessionLog: () => Promise.resolve(LOG),
  rejectDecision: () => new Promise<void>((resolve) => { rejection.finish = resolve }),
}))

afterEach(() => {
  cleanup()
  forgetDraft(threadDraftKey("t1"))
  resetResources()
})

it("a decision can be made on the phone: background, options and recommendation are there, a pick joins the draft", async () => {
  updateDraft(threadDraftKey("t1"), { text: "And hurry" })
  render(<ThreadBriefing threadId="t1" />)

  fireEvent.click(await screen.findByRole("button", { name: /Built.*1 decision/ }))
  const nextWeek = await screen.findByRole("button", { name: /Next week/ })
  expect(await screen.findByText("Tests pass.")).toBeTruthy()
  expect(screen.getByRole("button", { name: "Recommendation" })).toBeTruthy()
  fireEvent.click(nextWeek)

  expect(readDraft(threadDraftKey("t1")).text).toBe("And hurry\n\nD1 Ship it? → O2 Next week")
  expect(nextWeek.getAttribute("aria-pressed")).toBe("true")
})

it("a rejection keeps what was typed while it was under way, and drops only the answer", async () => {
  const draftKey = threadDraftKey("t1")
  updateDraft(draftKey, { text: "And hurry\n\nD1 Ship it? → O1 Now" })
  render(<ThreadBriefing threadId="t1" />)
  fireEvent.click(await screen.findByRole("button", { name: /Built.*1 decision/ }))
  fireEvent.click(await screen.findByRole("button", { name: "Reject D1" }))

  updateDraft(draftKey, { text: "And hurry, but keep the tests\n\nD1 Ship it? → O1 Now" })
  rejection.finish()

  await waitFor(() => expect(readDraft(draftKey).text).toBe("And hurry, but keep the tests"))
})
