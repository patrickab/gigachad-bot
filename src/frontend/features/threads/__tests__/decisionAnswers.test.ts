// How picking an option changes a draft that may already hold text and answers.
import { expect, it } from "vitest"
import type { SessionDecision } from "@/lib/domain/threads"
import { withPicked } from "../decisionAnswers"

const DECISION = { code: "D1", question: "Ship it?", options: ["Now", "Next week"] } as SessionDecision

it.each([
  ["follows what is typed", "And hurry", "O1 Now", "And hurry\n\nD1 Ship it? → O1 Now"],
  ["replaces another option", "D1 Ship it? → O1 Now", "O2 Next week", "D1 Ship it? → O2 Next week"],
  ["leaves when picked again", "And hurry\n\nD1 Ship it? → O1 Now", "O1 Now", "And hurry"],
  ["keeps the answer of another decision", "D11 Ship it? → O1 Now", "O1 Now", "D11 Ship it? → O1 Now\n\nD1 Ship it? → O1 Now"],
])("a picked option %s", (_case, draft, choice, expected) => {
  expect(withPicked(draft, DECISION, choice)).toBe(expected)
})
