// @vitest-environment node
import { expect, test } from "vitest"
import cases from "../../../../../genai-host/test/noteLinkCases.json"
import { linkedNote, withNoteLinks } from "../noteLinks"

const MARKDOWN_LINK = /\]\((#[^)]*)\)/g

function drawnLinks(body: string): (string | null)[] {
  const targets = [...withNoteLinks(body, () => undefined).matchAll(MARKDOWN_LINK)].map(([, href]) => linkedNote(href))
  return [...new Set(targets)]
}

test.each(cases)("$name", ({ body, links }) => {
  expect(drawnLinks(body)).toEqual(links)
})
