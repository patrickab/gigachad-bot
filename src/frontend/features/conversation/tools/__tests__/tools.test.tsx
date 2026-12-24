// How a tool call shows: its patches as paired lines, its row, and HTML in its output as a framed page.
import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { ToolCall, ToolRun } from "../types"
import { getResultDiff } from "../DiffView"
import { HTML_OUTPUT_KIND, renderHtmlOutput } from "../htmlOutput"
import { parsePiDisplayDiff, parseUnifiedPatch } from "../patch"
import { registerOutputRenderer, renderToolOutput } from "../renderers"
import { ToolCallRow } from "../ToolCallRow"

const editCall: ToolCall = { type: "toolCall", id: "call-1", name: "edit", arguments: { path: "src/app.ts", edits: [{ oldText: "a", newText: "b" }] } }

describe("patch parsing", () => {
  it("pairs removed and added lines of a unified patch", () => {
    const files = parseUnifiedPatch("--- a.ts\n+++ a.ts\n@@ -1,2 +1,2 @@\n keep\n-old\n+new\n")
    expect(files).toHaveLength(1)
    expect(files?.[0].rows.filter((row) => row.type === "line")).toEqual([
      { type: "line", left: { lineNo: 1, text: "keep", type: "context" }, right: { lineNo: 1, text: "keep", type: "context" } },
      { type: "line", left: { lineNo: 2, text: "old", type: "removed" }, right: { lineNo: 2, text: "new", type: "added" } },
    ])
  })

  it("splits a multi-file patch with its paths and drops text that is no patch", () => {
    const files = parseUnifiedPatch("--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n-a\n+b\n--- a/y.ts\n+++ b/y.ts\n@@ -3 +3 @@\n-c\n+d\n\\ No newline at end of file")
    expect(files?.map(({ oldPath, newPath }) => [oldPath, newPath])).toEqual([["a/x.ts", "b/x.ts"], ["a/y.ts", "b/y.ts"]])
    expect(files?.[1].rows.at(-1)).toEqual({ type: "hunk", text: "\\ No newline at end of file" })
    expect(parseUnifiedPatch("plain text output")).toBeNull()
  })

  it("parses Pi's display diff and derives new line numbers of context lines", () => {
    const files = parsePiDisplayDiff("   ...\n  4 keep\n- 5 old\n+ 5 new\n+ 6 more\n  6 tail")
    const lines = files?.[0].rows.filter((row) => row.type === "line") ?? []
    expect(lines.at(-1)).toEqual({ type: "line", left: { lineNo: 6, text: "tail", type: "context" }, right: { lineNo: 7, text: "tail", type: "context" } })
    expect(parsePiDisplayDiff("plain text output")).toBeNull()
  })

  it("prefers the unified patch of a Pi edit result", () => {
    expect(getResultDiff({ diff: "+1 x", patch: "--- a\n+++ a" })).toBe("--- a\n+++ a")
    expect(getResultDiff({ diff: "+1 x" })).toBe("+1 x")
    expect(getResultDiff(undefined)).toBeNull()
  })
})

describe("ToolCallRow", () => {
  it("shows a finished edit as a paired diff, open without a click", () => {
    const run: ToolRun = { running: false, isError: false, durationMs: 1200, result: { content: [{ type: "text", text: "Successfully replaced 1 block(s)" }], details: { diff: "- 1 old\n+ 1 new" } } }
    render(<ToolCallRow call={editCall} run={run} />)
    expect(screen.getByText("1.2s")).toBeTruthy()
    expect(screen.getByRole("button", { name: /done edit/ }).getAttribute("aria-expanded")).toBe("true")
    expect(screen.getByText("old")).toBeTruthy()
    expect(screen.getByText("new")).toBeTruthy()
    expect(screen.queryByText("Successfully replaced 1 block(s)")).toBeNull()
  })

  it("opens the file path without toggling the row", () => {
    const onOpenFile = vi.fn()
    render(<ToolCallRow call={editCall} onOpenFile={onOpenFile} />)
    fireEvent.click(screen.getByRole("button", { name: "src/app.ts" }))
    expect(onOpenFile).toHaveBeenCalledWith("src/app.ts")
    expect(screen.getByRole("button", { name: /not run edit/ }).getAttribute("aria-expanded")).toBe("true")
  })
})

describe("renderToolOutput with the text/html renderer", () => {
  afterEach(() => registerOutputRenderer(HTML_OUTPUT_KIND, renderHtmlOutput))

  const FALLBACK_TEXT = "fallback rendering"
  const renderOutput = (content: string) => render(<>{renderToolOutput(content, () => <p>{FALLBACK_TEXT}</p>)}</>)
  const frameDocuments = (container: HTMLElement) => [...container.querySelectorAll("iframe")].map((frame) => frame.getAttribute("srcdoc") ?? "")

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
