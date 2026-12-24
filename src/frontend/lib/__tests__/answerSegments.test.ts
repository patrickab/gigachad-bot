// Answers with a model's reasoning: a line added to an answer that broke off must count as answer text.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { answerText, appendAnswerLine } from "@/lib/answerSegments"

describe("appendAnswerLine", () => {
  it.each([
    ["without reasoning", "Half an answer", "Half an answer\n\nError: gone"],
    ["after ended reasoning", "<thought>\nhm\n</thought>\n\nHalf", "Half\n\nError: gone"],
    ["inside reasoning", "<thought>\nhm", "Error: gone"],
    ["right after the opening tag", "<thought>\n", "Error: gone"],
    ["after an opening tag and whitespace", "<thought>\n \n", "Error: gone"],
  ])("shows the line of an answer that broke off %s", (_case, content, shown) => {
    expect(answerText(appendAnswerLine(content, "Error: gone")).trim()).toBe(shown)
  })
})
