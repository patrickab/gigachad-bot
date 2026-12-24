// How a tool call shows: its patches, its coloured output, its row, and HTML in its output as a framed page.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { ToolCall, ToolRun } from "../types"
import { getResultDiff } from "../DiffView"
import { HTML_OUTPUT_KIND, renderHtmlOutput } from "../htmlOutput"
import { diffStats, parseToolDiff } from "../patch"
import { registerOutputRenderer, renderToolOutput } from "../renderers"
import { isDiffOutput, meaningSpans, terminalLines } from "../terminalText"
import { ToolCallRow } from "../ToolCallRow"

const editCall: ToolCall = { type: "toolCall", id: "call-1", name: "edit", arguments: { path: "src/app.ts", edits: [{ oldText: "a", newText: "b" }] } }

describe("patch parsing", () => {
  it("splits a multi-file patch with its paths and drops text that is no diff", () => {
    const files = parseToolDiff("--- a/x.ts\n+++ b/x.ts\n@@ -1 +1 @@\n-a\n+b\n--- a/y.ts\n+++ b/y.ts\n@@ -3 +3,2 @@\n-c\n+d\n+e")
    expect(files?.map(({ oldPath, newPath }) => [oldPath, newPath])).toEqual([["a/x.ts", "b/x.ts"], ["a/y.ts", "b/y.ts"]])
    expect(diffStats(files!)).toEqual({ added: 3, removed: 2 })
    expect(parseToolDiff("plain text output")).toBeNull()
  })

  it("parses Pi's display diff and derives new line numbers of context lines", () => {
    const files = parseToolDiff("   ...\n  4 keep\n- 5 old\n+ 5 new\n+ 6 more\n  6 tail")
    expect(files?.[0].lines.at(-1)).toEqual({ kind: "context", text: "tail", oldNumber: 6, newNumber: 7 })
  })

  it("prefers the unified patch of a Pi edit result", () => {
    expect(getResultDiff({ diff: "+1 x", patch: "--- a\n+++ a" })).toBe("--- a\n+++ a")
    expect(getResultDiff({ diff: "+1 x" })).toBe("+1 x")
    expect(getResultDiff(undefined)).toBeNull()
  })
})

describe("terminal text", () => {
  const toned = (line: string) => meaningSpans(line).filter((span) => span.tone).map((span) => [span.tone, span.text])

  it("keeps the output's own ANSI colours, across lines, and drops other escapes", () => {
    expect(terminalLines("\u001b[2K\u001b[31mred\nstill\u001b[0m plain \u001b[38;5;208mx")).toEqual([
      [{ text: "red", tone: "red" }],
      [{ text: "still", tone: "red" }, { text: " plain " }, { text: "x", color: "rgb(255 135 0)" }],
    ])
  })

  it("shows the last state of a line rewritten in place", () => {
    expect(terminalLines("10%\r50%\r100%\r\ndone")).toEqual(["100%", "done"])
  })

  it("colours results, paths and numbers of plain output, and no count of zero as an error", () => {
    expect(toned("FAILED tests/test_x.py:218::test_end")).toEqual([["red", "FAILED"], ["blue", "tests/test_x.py:218"]])
    expect(toned("1 failed, 11 passed in 7.91s")).toEqual([["red", "1 failed"], ["green", "11 passed"], ["number", "7.91s"]])
    expect(toned("0 errors, and/or 4f106206d")).toEqual([["dim", "0 errors"]])
  })

  it("colours whole lines of a diff only", () => {
    expect(isDiffOutput("diff --git a/x b/x\n@@ -1 +1 @@")).toBe(true)
    expect(isDiffOutput("- a list\n+ more")).toBe(false)
    expect(meaningSpans("-old", true)).toEqual([{ text: "-old", tone: "red" }])
  })
})

describe("ToolCallRow", () => {
  const callOf = (name: string, args: ToolCall["arguments"]): ToolCall => ({ type: "toolCall", id: "call", name, arguments: args })
  const doneWith = (text: string, extra: Partial<ToolRun> = {}): ToolRun => ({ running: false, isError: false, result: { content: [{ type: "text", text }] }, ...extra })
  const numberedLines = (count: number) => Array.from({ length: count }, (_, index) => `line ${index + 1}`).join("\n")

  it.each([
    ["a read's range", callOf("read", { path: "a.ts", limit: 20 }), doneWith("text"), "limit"],
    ["a failed edit it cannot preview", callOf("edit", { path: "a.ts", edits: "broken" }), doneWith("Invalid edits", { isError: true }), "edits"],
  ])("keeps %s readable behind the input button", (_name, call, run, argument) => {
    render(<ToolCallRow call={call} run={run} />)
    if (!screen.queryByRole("button", { name: "Show full input" })) fireEvent.click(screen.getAllByRole("button")[0])
    fireEvent.click(screen.getByRole("button", { name: "Show full input" }))
    expect(screen.getByText(argument)).toBeInTheDocument()
  })

  it("offers no input button for a read of a whole file", () => {
    render(<ToolCallRow call={callOf("read", { path: "a.ts" })} run={doneWith("text")} />)
    fireEvent.click(screen.getAllByRole("button")[0])
    expect(screen.queryByText("Show full input")).toBeNull()
  })

  it("shows a finished edit as a diff with its counts, open without a click", () => {
    const run: ToolRun = { running: false, isError: false, durationMs: 1200, result: { content: [{ type: "text", text: "Successfully replaced 1 block(s)" }], details: { diff: "- 1 old\n+ 1 new\n+ 2 more" } } }
    render(<ToolCallRow call={editCall} run={run} />)
    expect(screen.getByText("1.2s")).toBeTruthy()
    expect(screen.getByText("+2")).toBeTruthy()
    expect(screen.getByText("−1")).toBeTruthy()
    expect(screen.getByRole("button", { name: /done Edit/ }).getAttribute("aria-expanded")).toBe("true")
    expect(screen.getByText("old")).toBeTruthy()
    expect(screen.queryByText("Successfully replaced 1 block(s)")).toBeNull()
  })

  it("titles a shell call with its description, the command shown once open", () => {
    render(<ToolCallRow call={callOf("bash", { description: "Verify output colours", command: "make check" })} run={doneWith("ok")} />)
    expect(screen.getByText("Verify output colours")).toBeTruthy()
    expect(screen.queryByText("make check")).toBeNull()
    fireEvent.click(screen.getAllByRole("button")[0])
    expect(document.querySelector(".pi-tool-call-details")!.textContent).toContain("make check")
  })

  it("shows the result's estimated tokens, and a run time from one second on", () => {
    const timed = (durationMs: number): ToolRun => ({ ...doneWith("x".repeat(4800)), durationMs })
    const { rerender } = render(<ToolCallRow call={callOf("bash", { command: "a" })} run={timed(400)} />)
    expect(screen.getByText("~1.2k")).toBeTruthy()
    expect(document.querySelector(".pi-activity-row-duration")!.textContent).toBe("")
    rerender(<ToolCallRow call={callOf("bash", { command: "a" })} run={timed(1_205_000)} />)
    expect(screen.getByText("20m 5s")).toBeTruthy()
  })

  it("counts a running call's time up from its start and keeps its output inside the row", () => {
    vi.useFakeTimers({ now: Date.parse("2026-01-01T00:00:17Z") })
    try {
      const run: ToolRun = { running: true, isError: false, startedAt: "2026-01-01T00:00:00Z", result: { content: [{ type: "text", text: "raw line" }] } }
      render(<ToolCallRow call={callOf("bash", { command: "a" })} run={run} />)
      expect(screen.getByText("17s")).toBeTruthy()
      expect(screen.queryByText("raw line")).toBeNull()
      act(() => { vi.advanceTimersByTime(2000) })
      expect(screen.getByText("19s")).toBeTruthy()
    } finally { vi.useRealTimers() }
  })

  it("shows a failed edit's attempt together with the error", () => {
    render(<ToolCallRow call={editCall} run={doneWith("Could not find the text", { isError: true })} />)
    expect(screen.getByText("a")).toBeTruthy()
    expect(screen.getByText("Could not find the text")).toBeTruthy()
  })

  it("follows a file while it is written", () => {
    const { container } = render(<ToolCallRow call={callOf("write", { path: "a.txt", content: numberedLines(40) })} streaming />)
    expect(screen.getByText("writing · 40 lines")).toBeTruthy()
    expect(container.textContent).toContain("line 40")
    expect(screen.queryByText("line 1")).toBeNull()
  })

  it("shows a long output's end first, the rest on demand", () => {
    const { container } = render(<ToolCallRow call={callOf("bash", { command: "seq" })} run={doneWith(numberedLines(60))} />)
    fireEvent.click(screen.getByRole("button", { name: /done Shell/ }))
    const outputLines = () => container.querySelector(".pi-tool-call-output")!.textContent!.split("\n")
    expect(outputLines()).toHaveLength(24)
    expect(outputLines().at(-1)).toBe("line 60")
    fireEvent.click(screen.getByRole("button", { name: "Show 36 earlier lines" }))
    expect(outputLines()).toHaveLength(60)
  })

  it("names a failed command's exit code", () => {
    render(<ToolCallRow call={callOf("bash", { command: "false" })} run={doneWith("oops\n\nCommand exited with code 2", { isError: true })} />)
    expect(screen.getByText("exit 2")).toBeTruthy()
  })

  it("names an MCP tool without its server", () => {
    render(<ToolCallRow call={callOf("mcp__gigachad__browser", { commands: ["open x", "snapshot"] })} run={doneWith("ok")} />)
    expect(screen.getByRole("button", { name: /done Browser open x, snapshot/ })).toBeTruthy()
  })

  it("shows output as text, never as markup", () => {
    const { container } = render(<ToolCallRow call={callOf("bash", { command: "cat x" })} run={doneWith("<img src=x> **bold**")} />)
    fireEvent.click(screen.getByRole("button", { name: /done Shell/ }))
    expect(container.querySelector("img")).toBeNull()
    expect(container.querySelector(".pi-tool-call-output")!.textContent).toBe("<img src=x> **bold**")
  })

  it("opens the file path without toggling the row", () => {
    const onOpenFile = vi.fn()
    render(<ToolCallRow call={editCall} onOpenFile={onOpenFile} />)
    fireEvent.click(screen.getByRole("button", { name: "src/app.ts" }))
    expect(onOpenFile).toHaveBeenCalledWith("src/app.ts")
    expect(screen.getByRole("button", { name: /not run Edit/ }).getAttribute("aria-expanded")).toBe("true")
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
