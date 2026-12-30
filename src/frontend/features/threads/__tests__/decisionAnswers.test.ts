// How picking an option changes a draft that may already hold text and answers.
import { expect, it } from "vitest"
import type { SessionDecision } from "@/lib/domain/threads"
import { withPickedOption } from "../decisionAnswers"

const DECISION = { code: "D1", question: "Ship it?", options: ["Now", "Next week"] } as SessionDecision

it.each([
  ["follows what is typed", "And hurry", 0, "And hurry\n\nD1 Ship it? → O1 Now"],
  ["replaces another option", "D1 Ship it? → O1 Now", 1, "D1 Ship it? → O2 Next week"],
  ["leaves when picked again", "And hurry\n\nD1 Ship it? → O1 Now", 0, "And hurry"],
  ["keeps the answer of another decision", "D11 Ship it? → O1 Now", 0, "D11 Ship it? → O1 Now\n\nD1 Ship it? → O1 Now"],
])("a picked option %s", (_case, draft, index, expected) => {
  expect(withPickedOption(draft, DECISION, index)).toBe(expected)
})
