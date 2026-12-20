import { render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { HTML_OUTPUT_KIND, renderHtmlOutput } from "../htmlOutput"
import { registerOutputRenderer, renderToolOutput } from "../renderers"

const FALLBACK_TEXT = "fallback rendering"

function renderOutput(content: string) {
  return render(<>{renderToolOutput(content, () => <p>{FALLBACK_TEXT}</p>)}</>)
}

function frameDocuments(container: HTMLElement): string[] {
  return [...container.querySelectorAll("iframe")].map((frame) => frame.getAttribute("srcdoc") ?? "")
}

describe("renderToolOutput with the text/html renderer", () => {
  afterEach(() => registerOutputRenderer(HTML_OUTPUT_KIND, renderHtmlOutput))

  it.each([
    { name: "doctype document", content: "<!DOCTYPE html><p>chart</p>", html: ["<p>chart</p>"] },
    { name: "html element document", content: "\n<html><body>table</body></html>\n", html: ["<html><body>table</body></html>"] },
    { name: "fence alone", content: "```html\n<b>bold</b>\n```", html: ["<b>bold</b>"] },
    { name: "two fences", content: "```html\n<i>a</i>\n```\n```html\n<i>b</i>\n```", html: ["<i>a</i>", "<i>b</i>"] },
  ])("frames the HTML of a $name", ({ content, html }) => {
    const { container } = renderOutput(content)
    const documents = frameDocuments(container)
    expect(documents).toHaveLength(html.length)
    documents.forEach((document, index) => expect(document.endsWith(html[index])).toBe(true))
    expect(screen.queryByText(FALLBACK_TEXT)).toBeNull()
  })

  it("keeps the text around a fence as text", () => {
    const { container } = renderOutput("Here is the chart:\n```html\n<svg></svg>\n```\nDone.")
    expect(frameDocuments(container)).toHaveLength(1)
    expect(frameDocuments(container)[0].endsWith("<svg></svg>")).toBe(true)
    expect(screen.getByText("Here is the chart:")).toBeTruthy()
    expect(screen.getByText("Done.")).toBeTruthy()
  })

  it.each([
    { name: "plain text", content: "3 files changed" },
    { name: "another fence", content: "```js\nconsole.log('<div>')\n```" },
    { name: "diff of an html file", content: "--- a/index.html\n+++ b/index.html\n-<html>\n+<html lang=\"en\">" },
    { name: "log line with a tag", content: "warn: unexpected <div> in template" },
    { name: "inline html mention", content: "use ```html``` fences for markup" },
  ])("falls back for $name", ({ content }) => {
    const { container } = renderOutput(content)
    expect(frameDocuments(container)).toHaveLength(0)
    expect(screen.getByText(FALLBACK_TEXT)).toBeTruthy()
  })

  it("lets a later registration of the kind win and pass on through next", () => {
    registerOutputRenderer(HTML_OUTPUT_KIND, (content, next) => (content === "mine" ? <p>replaced</p> : next()))

    const replaced = renderOutput("mine")
    expect(screen.getByText("replaced")).toBeTruthy()
    replaced.unmount()

    const { container } = renderOutput("<!doctype html><p>chart</p>")
    expect(frameDocuments(container)).toHaveLength(0)
    expect(screen.getByText(FALLBACK_TEXT)).toBeTruthy()
  })
})
