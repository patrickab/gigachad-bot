import { describe, expect, it } from "vitest"
import { anchorAt, anchorOfLines, commentsMessage, holdsWordsOf, linesOf, locate, type PassageComment } from "../passage"

const TEXT = "# Title\n\nfirst item: done\nsecond item: done\n\nThe end.\n"
const anchorOf = (text: string, quote: string, from = text.indexOf(quote)) => anchorAt(text, from, from + quote.length)

describe("locate", () => {
  it("keeps the place in an unchanged text, also of a repeated quote", () => {
    const second = TEXT.lastIndexOf("done")
    expect(locate(TEXT, anchorOf(TEXT, "done", second))).toBe(second)
  })
  it("follows a passage that moved", () => {
    const moved = `intro\n\n${TEXT}`
    expect(locate(moved, anchorOf(TEXT, "The end"))).toBe(moved.indexOf("The end"))
  })
  it("tells repeated quotes apart by the text around them", () => {
    const moved = `intro\n\n${TEXT}`
    expect(locate(moved, anchorOf(TEXT, "done", TEXT.lastIndexOf("done")))).toBe(moved.lastIndexOf("done"))
  })
  it("answers null for a changed passage and for places that fit equally well", () => {
    expect(locate(TEXT.replace("The end", "Fin"), anchorOf(TEXT, "The end"))).toBeNull()
    expect(locate("x\nx\n", { ...anchorOf("x", "x"), before: "?", after: "?" })).toBeNull()
  })
})

it("counts lines without the line break a selection ends on", () => {
  expect(linesOf(TEXT, TEXT.indexOf("first"), TEXT.indexOf("\nThe end"))).toEqual({ start: 3, end: 4 })
})

it("remembers whole lines, none that the text does not have", () => {
  expect(anchorOfLines(TEXT, { start: 3, end: 4 })).toEqual(anchorOf(TEXT, "first item: done\nsecond item: done"))
  expect(anchorOfLines(TEXT, { start: 3, end: 40 })).toBeNull()
  expect(anchorOfLines("one\n\ntwo", { start: 2, end: 2 })).toBeNull()
})

it.each([
  ["the same words between commands", "They \\emph{jump} very far.", "They jump very far", true],
  ["a ligature of the PDF", "The first \\alert{finding}", "The \uFB01rst \uFB01nding", true],
  ["other text", "Frogs live near water.", "They jump very far", false],
  ["only the start of the passage", "They jump very far", "They jump very far and land softly", false],
  ["words inside other words", "Another farmland jumper theyre", "They jump far", false],
  ["too few words to tell by", "The model learns fast", "model", false],
  ["nothing but a formula", "$E = mgh$", "E = m g h", false],
])("tells whether source lines hold a shown passage: %s", (_case, source, shown, holds) => {
  expect(holdsWordsOf(source, shown)).toBe(holds)
})

describe("commentsMessage", () => {
  const file = { key: "/a.md", name: "/a.md", isReadable: true }
  const comment = (id: string, quote: string, note: string, change: Partial<PassageComment> = {}): PassageComment => {
    const at = TEXT.indexOf(quote)
    return { id, document: file, anchor: anchorAt(TEXT, at, at + quote.length), text: quote, lines: linesOf(TEXT, at, at + quote.length), note, ...change }
  }

  it("names a document once and lists its comments in reading order", () => {
    expect(commentsMessage([comment("b", "The end.", "Longer"), comment("a", "first item", "Which?")])).toBe(
      "Comments on /a.md:\n\n1. line 3:\n   > first item\n\n   Which?\n\n2. line 6:\n   > The end.\n\n   Longer",
    )
  })
  it("shortens a long quote only where the agent can read the lines", () => {
    const long = "word ".repeat(100).trim()
    const readable = commentsMessage([comment("a", "first item", "n", { text: long })])
    expect(readable).toContain(" … ")
    expect(readable.length).toBeLessThan(200)
    const reply = { key: "m1", name: "your reply", isReadable: false }
    expect(commentsMessage([comment("a", "first item", "n", { text: long, document: reply, lines: null })])).toContain(long)
  })
  it("quotes a changed passage in full and says so", () => {
    const message = commentsMessage([comment("a", "first item", "n", { isChanged: true })])
    expect(message).toContain("the text has changed since")
    expect(message).not.toContain("line 3")
  })
  it("never starts with a note that would run as a command", () => {
    expect(commentsMessage([comment("a", "first item", "/clear")])).toMatch(/^Comments on/)
  })
})
