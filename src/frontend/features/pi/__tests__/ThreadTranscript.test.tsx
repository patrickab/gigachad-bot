// Tests how an agent thread's items are drawn as a conversation and where a jump scrolls.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { registerToolRenderer } from "@/features/conversation/tools/renderers"
import type { ToolRun } from "@/features/conversation/tools/types"
import type { Json, ThreadContextFold, ThreadItem, Transcript } from "@/lib/client"
import { ThreadTranscript } from "../ThreadTranscript"
import { CARD_FIXTURES } from "./factoryCardFixtures"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const fileLinks = { base: "/repo", open: () => {} }
const AT = "2026-01-01T00:00:00Z"

function history(turnCount: number): ThreadItem[] {
  return Array.from({ length: turnCount }, (_, index): ThreadItem[] => [
    { kind: "user", itemId: `u${index}`, text: `Prompt ${index}`, images: [], contextLabels: [] },
    { kind: "assistant", itemId: `a${index}`, text: `Answer ${index}` },
  ]).flat()
}

const transcriptOf = (items: ThreadItem[]): Transcript => ({ items, streaming: null, status: "idle", dialog: null })

/** The elements a jump scrolled into view, in order. */
let scrolled: Element[] = []
beforeEach(() => {
  scrolled = []
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (this: Element) { scrolled.push(this) })
})
afterEach(() => { vi.restoreAllMocks() })

describe("ThreadTranscript factory call", () => {
  it("shows the card the call's result carries in place of the plain row", () => {
    const call: ThreadItem = {
      kind: "toolCall", itemId: "f1", callId: "f1", toolName: "factory", args: { action: "waves.get", id: "0a1b2c3d" },
      result: { content: "plain result text", isError: false, images: [], card: CARD_FIXTURES.decision as unknown as Json },
    }
    const { container } = render(<ThreadTranscript transcript={transcriptOf([call])} fileLinks={fileLinks} />)
    fireEvent.click(screen.getByRole("button", { name: /^Process details/ }))
    expect(screen.getByText(CARD_FIXTURES.decision.title)).toBeTruthy()
    expect(container.querySelector(".pi-activity-row")).toBeNull()
  })
})

describe("ThreadTranscript tool run time", () => {
  it("shows on the row how long the tool ran, and nothing when that is unknown", () => {
    const call = (itemId: string, durationMs?: number): ThreadItem => ({
      kind: "toolCall", itemId, callId: itemId, toolName: "edit", args: { path: `${itemId}.ts` },
      result: { content: "ok", isError: false, images: [], ...(durationMs !== undefined && { durationMs }) },
    })
    const { container } = render(<ThreadTranscript transcript={transcriptOf([call("timed", 8400), call("untimed")])} fileLinks={fileLinks} />)
    fireEvent.click(screen.getByRole("button", { name: /^Process details/ }))
    expect(container.querySelectorAll(".pi-activity-row")).toHaveLength(2)
    const durations = [...container.querySelectorAll(".pi-activity-row-duration")].map((element) => element.textContent)
    expect(durations).toEqual(["8.4s", ""])
  })
})

describe("ThreadTranscript tool run", () => {
  it("stays the same object while its call is unchanged, so its row's memo holds", () => {
    const runs = new Map<string, ToolRun | undefined>()
    registerToolRenderer("probe", (call, run, next) => {
      runs.set(call.id, run)
      return next()
    })
    const call = (callId: string, content: string): ThreadItem =>
      ({ kind: "toolCall", itemId: callId, callId, toolName: "probe", args: {}, result: { content, isError: false, images: [] } })
    const unchanged = call("unchanged", "ok")
    const transcriptWith = (changed: ThreadItem): Transcript => ({ ...transcriptOf([unchanged, changed]), status: "running" })
    const { rerender } = render(<ThreadTranscript transcript={transcriptWith(call("changed", "first"))} fileLinks={fileLinks} />)
    const firstRuns = new Map(runs)

    rerender(<ThreadTranscript transcript={transcriptWith(call("changed", "second"))} fileLinks={fileLinks} />)

    expect(runs.get("unchanged")).toBe(firstRuns.get("unchanged"))
    expect(runs.get("changed")).not.toBe(firstRuns.get("changed"))
  })
})

describe("ThreadTranscript file edit", () => {
  it("shows the patch the edit's result carries, with its line numbers and the lines around the change", () => {
    const edit: ThreadItem = {
      kind: "toolCall", itemId: "e1", callId: "e1", toolName: "edit", args: { path: "a.txt", edits: [{ oldText: "old", newText: "new" }] },
      result: { content: "Successfully replaced 1 block(s)", isError: false, images: [], diff: "--- a.txt\n+++ a.txt\n@@ -41,2 +41,2 @@\n line before\n-old\n+new\n" },
    }
    const { container } = render(<ThreadTranscript transcript={transcriptOf([edit])} fileLinks={fileLinks} />)
    fireEvent.click(screen.getByRole("button", { name: /^Process details/ }))
    const diff = container.querySelector(".pi-code")
    expect(diff).toHaveTextContent(/41\s*line before\s*42\D*old\s*42\D*new/)
    expect(container.querySelector(".pi-activity-row-outcome")).toHaveTextContent("+1−1")
  })
})

describe("ThreadTranscript codemode call", () => {
  const SCRIPT = "const files = await tools.ls({})"
  const codemodeCall: ThreadItem = {
    kind: "toolCall", itemId: "call-script", callId: "k1", toolName: "codemode", args: { code: SCRIPT },
    result: { content: "Script completed: 3 files", isError: false, images: [] },
    nestedCalls: [
      { callId: "k1/1", parentCallId: "k1", toolName: "ls", args: { path: "." }, result: { content: "", isError: false } },
      { callId: "k1/2", parentCallId: "k1", toolName: "bash", args: { command: "false" }, result: { content: "exit code 1", isError: true } },
      { callId: "k1/3", parentCallId: "k1", toolName: "grep", args: null },
    ],
  }
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u0", text: "List the files", images: [], contextLabels: [] },
    codemodeCall,
    { kind: "assistant", itemId: "a0", text: "Three files." },
  ]

  it("shows the call as one row holding its script, output and nested calls, counted once", () => {
    const { container } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)

    fireEvent.click(screen.getByRole("button", { name: "Process details · 1 message · 1 tool call" }))
    expect(container.querySelectorAll(".pi-activity-row")).toHaveLength(1)
    fireEvent.click(screen.getByRole("button", { name: /done codemode/ }))

    expect(container.querySelector(".pi-tool-call-code")?.textContent).toContain(SCRIPT)
    expect(container.querySelector(".pi-tool-call-output")?.textContent).toBe("Script completed: 3 files")
    const nestedEntries = [...container.querySelectorAll("[data-nested-call]")].map((entry) => entry.textContent)
    expect(nestedEntries).toEqual([
      expect.stringMatching(/^succeeded\s*ls/),
      expect.stringMatching(/^failed\s*bash.*exit code 1$/),
      expect.stringMatching(/^not finished\s*grep\s*arguments not kept$/),
    ])
    expect(container.querySelectorAll(".pi-activity-row")).toHaveLength(1)
  })
})

describe("ThreadTranscript UI parts", () => {
  const part = (tool: string, content: Json): ThreadItem =>
    ({ kind: "uiPart", itemId: `ui-part:${tool}`, callId: tool, tool, at: AT, content })

  it("shows a shell run as its command and output, with what the model gets of it", () => {
    const run = part("shell", { command: "git status", output: "clean", exitCode: 1, truncated: true, context: true, contextPending: true })
    render(<ThreadTranscript transcript={transcriptOf([...history(1), run])} fileLinks={fileLinks} />)
    expect(screen.getByText("$ git status")).toBeTruthy()
    expect(screen.getByText("clean")).toBeTruthy()
    expect(screen.getByText("exit 1 · output truncated · goes with the next message")).toBeTruthy()
  })

  it("shows a part without a renderer as its content", () => {
    render(<ThreadTranscript transcript={transcriptOf([...history(1), part("unknown-tool", "plain words")])} fileLinks={fileLinks} />)
    expect(screen.getByText("plain words")).toBeTruthy()
  })
})

/** A fold of turns `fromTurn` to `toTurn` (0-based) of `history`. */
function fold(title: string, fromTurn: number, toTurn: number, children: ThreadContextFold[] = []): ThreadContextFold {
  return { fromItemId: `u${fromTurn}`, toItemId: `a${toTurn}`, summary: `${title} summary`, freedTokens: 900, title, ledger: [`${title} decision`], children }
}

const foldItem = (itemId: string, contextFold: ThreadContextFold): ThreadItem => ({ kind: "contextFolded", itemId, ...contextFold })

const bashCall = (callId: string, command: string): ThreadItem =>
  ({ kind: "toolCall", itemId: `call-${callId}`, callId, toolName: "bash", args: { command }, result: { content: command, isError: false, images: [] } })

const shown = (text: string) => screen.queryAllByText(text).length > 0

describe("folded context", () => {
  // Six turns: the first fold holds turns 0-1, the second 2-3, the epoch both
  const brainstorm = fold("Canvas brainstorm", 0, 1)
  const canvasUi = fold("Canvas UI", 2, 3)
  const items: ThreadItem[] = [
    ...history(6),
    foldItem("fold-1", brainstorm),
    foldItem("fold-2", canvasUi),
    foldItem("fold-3", fold("First canvas iteration", 0, 3, [brainstorm, canvasUi])),
  ]

  it("hides folded turns behind one row with title and ledger, and opens an epoch into its earlier folds", () => {
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(shown("Prompt 0")).toBe(false)
    expect(shown("Prompt 3")).toBe(false)
    expect(shown("Prompt 4")).toBe(true)
    expect(screen.queryByRole("button", { name: /Canvas brainstorm/ })).toBeNull()

    // The epoch opens into its two folds; their turns stay hidden
    fireEvent.click(screen.getByRole("button", { name: /^Folded · First canvas iteration · 4 turns · ~\S+ → \S+ tok$/ }))
    expect(screen.getByText("First canvas iteration decision")).toBeTruthy()
    expect(shown("Prompt 0")).toBe(false)

    fireEvent.click(screen.getByRole("button", { name: /Folded · Canvas brainstorm · 2 turns/ }))
    expect(shown("Prompt 0")).toBe(true)
    expect(shown("Prompt 1")).toBe(true)
    expect(shown("Prompt 2")).toBe(false)

    // Closing the epoch hides everything below it again
    fireEvent.click(screen.getByRole("button", { name: /Folded · First canvas iteration/ }))
    expect(shown("Prompt 0")).toBe(false)
    expect(screen.queryByRole("button", { name: /Canvas brainstorm/ })).toBeNull()
  })

  it("shows the context before and after, estimating the freed tokens from the folded items when the harness reports none", () => {
    const unmeasured = { ...fold("Setup", 0, 0), freedTokens: null, summary: "", ledger: [] }
    const longHistory: ThreadItem[] = [
      { kind: "user", itemId: "u0", text: "x".repeat(4000), images: [], contextLabels: [] },
      { kind: "assistant", itemId: "a0", text: "y".repeat(4000) },
      ...history(2).slice(2),
    ]
    render(<ThreadTranscript transcript={transcriptOf([...longHistory, foldItem("fold-1", unmeasured)])} fileLinks={fileLinks} />)
    expect(screen.getByRole("button", { name: "Folded · Setup · 1 turn · ~2k → 0 tok" })).toBeTruthy()
  })

  it("ignores a fold whose range is not in the transcript", () => {
    const elsewhere = { ...fold("Elsewhere", 0, 1), fromItemId: "gone" }
    render(<ThreadTranscript transcript={transcriptOf([...history(3), foldItem("fold-9", elsewhere)])} fileLinks={fileLinks} />)
    expect(screen.queryByRole("button", { name: /Elsewhere/ })).toBeNull()
    expect(shown("Prompt 0")).toBe(true)
  })
})

describe("pruned context", () => {
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u0", text: "Prompt", images: [], contextLabels: [] },
    { kind: "reasoning", itemId: "r1", text: "plan the pruned call" },
    bashCall("c1", "echo pruned-call"),
    bashCall("c2", "echo kept-call"),
    { kind: "contextPruned", itemId: "prune-1", callIds: ["c1"], summary: "Kept fact", freedTokens: 1200 },
    { kind: "assistant", itemId: "a1", text: "Done" },
  ]

  it("hides the calls a summary covers and brings them back boxed, with a jump to them", () => {
    const { container } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    // Only the call the agent still sees is counted, the pruned call's reasoning goes with it
    expect(screen.getByText(/Process details/).textContent).toMatch(/1 message · 1 tool call$/)
    const toggle = screen.getByRole("button", { name: "Pruned context · 1 tool call · ~1.21k → 5 tok" })

    fireEvent.click(toggle)
    expect(screen.getByText("Kept fact")).toBeTruthy()
    const box = container.querySelector("[data-pruned-call~='c1']")
    expect(box?.textContent).toMatch(/echo pruned-call/)
    expect(box?.textContent).toMatch(/Thinking/)
    expect(box?.textContent).not.toMatch(/echo kept-call/)

    act(() => fireEvent.click(screen.getByRole("button", { name: "Show in 1 answer" })))
    expect(scrolled).toContain(container.querySelector("[data-pruned-call~='c1']"))

    fireEvent.click(toggle)
    expect(container.querySelector("[data-pruned-call]")).toBeNull()
  })

  it("keeps a fold whose range ends on it", () => {
    const [prompt, , prunedCall, , summary] = items
    const foldedItems: ThreadItem[] = [
      prompt, prunedCall, summary,
      { kind: "user", itemId: "u1", text: "Next prompt", images: [], contextLabels: [] },
      foldItem("fold-1", { ...fold("Setup", 0, 0), toItemId: summary.itemId }),
    ]
    render(<ThreadTranscript transcript={transcriptOf(foldedItems)} fileLinks={fileLinks} />)
    expect(screen.getByRole("button", { name: /Folded · Setup/ })).toBeTruthy()
  })

  it("jumps to a call in a folded turn, opening the fold that hides it", () => {
    const [prompt, reasoning, prunedCall, keptCall, summary, answer] = items
    const foldedItems: ThreadItem[] = [
      prompt, reasoning, prunedCall, keptCall,
      { kind: "user", itemId: "u1", text: "Next prompt", images: [], contextLabels: [] }, summary, answer,
      foldItem("fold-1", { ...fold("Setup", 0, 0), toItemId: keptCall.itemId }),
    ]
    const { container } = render(<ThreadTranscript transcript={transcriptOf(foldedItems)} fileLinks={fileLinks} />)
    fireEvent.click(screen.getByRole("button", { name: /^Pruned context/ }))
    expect(container.querySelector("[data-pruned-call~='c1']")).toBeNull()

    act(() => fireEvent.click(screen.getByRole("button", { name: "Show in 1 answer" })))
    const call = container.querySelector("[data-pruned-call~='c1']")
    expect(call).not.toBeNull()
    expect(scrolled).toContain(call)
    expect(screen.getByRole("button", { name: /Folded · Setup/ }).getAttribute("aria-expanded")).toBe("true")
  })
})

describe("tool images", () => {
  const image = (id: string) => ({ url: `/api/threads/t/images/${id}`, mimeType: "image/png" })
  const call = (callId: string, toolName: string): ThreadItem =>
    ({ kind: "toolCall", itemId: `call-${callId}`, callId, toolName, args: {}, result: { content: callId, isError: false, images: [image(callId)] } })
  const prompt: ThreadItem = { kind: "user", itemId: "u0", text: "Look", images: [], contextLabels: [] }
  const answer: ThreadItem = { kind: "assistant", itemId: "a1", text: "Done" }
  const shownImages = (container: HTMLElement) => [...container.querySelectorAll("img")].map((img) => img.src.split("/").at(-1))

  it("show below closed process details and in their call's row once open, never twice", () => {
    const items = [prompt, call("shot", "mcp__gigachad__browser"), call("other", "codemode"), answer]
    const { container } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(shownImages(container)).toEqual(["shot", "other"])
    fireEvent.click(screen.getByRole("button", { name: /Process details/ }))
    expect(shownImages(container)).toEqual(["shot", "other"])
  })

  it("stay in a pruned box while the summary that covers their call is closed", () => {
    const items: ThreadItem[] = [
      prompt, call("shot", "browser"), call("other", "codemode"),
      { kind: "contextPruned", itemId: "prune-1", callIds: ["shot", "other"], summary: "Fact", freedTokens: 10 }, answer,
    ]
    const { container } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(screen.queryByText(/Process details/)).toBeNull()
    expect(shownImages(container)).toEqual(["shot", "other"])
    expect(container.querySelector("[data-pruned-call~='shot'] img")).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: /^Pruned context/ }))
    expect(shownImages(container)).toEqual(["shot", "other"])
  })

  it("each show once when calls of the same tool come and go", () => {
    const draw = (...ids: string[]) => <ThreadTranscript transcript={transcriptOf([prompt, ...ids.map((id) => call(id, "codemode")), answer])} fileLinks={fileLinks} />
    const { container, rerender } = render(draw("b1", "b2"))
    for (const ids of [["b1", "b2"], ["c0", "b1", "b2"], ["c0"]]) {
      rerender(draw(...ids))
      expect(shownImages(container)).toEqual(ids)
    }
  })

  it("show in a collapsed turn", () => {
    const { container } = render(<ThreadTranscript transcript={transcriptOf([prompt, call("shot", "codemode"), answer, ...history(6).slice(2)])} fileLinks={fileLinks} />)
    expect(shownImages(container)).toEqual(["shot"])
    expect(container.querySelector(".gc-turn-preview img")).toBeTruthy()
  })
})

describe("skill fold", () => {
  it("shows a prompt opening with a skill block as a skill fold before its text", () => {
    const prompt = '<skill name="review" location="/skills/review/SKILL.md">\nRead every diff line.\n</skill>\n\nReview my change'
    const items: ThreadItem[] = [
      { kind: "user", itemId: "u0", text: prompt, images: [], contextLabels: [] },
      { kind: "assistant", itemId: "a0", text: "Reviewed" },
    ]
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(shown("Review my change")).toBe(true)
    expect(shown("Read every diff line.")).toBe(false)

    fireEvent.click(screen.getByRole("button", { name: "Skill · review" }))
    expect(shown("Read every diff line.")).toBe(true)
  })
})

describe("factory notices", () => {
  const notice = (itemId: string, text: string): ThreadItem => ({
    kind: "contextInjected", itemId, text, summary: text, outcome: "info", source: { kind: "toolServer", server: "factory" },
  })

  it("folds neighbouring notices into one row, which opens to one line each", () => {
    const items: ThreadItem[] = [
      { kind: "user", itemId: "u1", text: "Go", images: [], contextLabels: [] },
      notice("n1", "factory: wave a was merged  id 11111111  merged  2/2 done  $1.50"),
      notice("n2", "factory: task b is blocked  id 22222222  blocked\n  why: gates failed"),
      { kind: "assistant", itemId: "a1", text: "Noted." },
    ]
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)

    fireEvent.click(screen.getByRole("button", { name: "2 factory updates · task b is blocked" }))
    expect(screen.getByRole("button", { name: /wave a was merged/ })).toBeTruthy()
    expect(screen.queryByText("gates failed")).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "task b is blocked" }))
    expect(screen.getByText("gates failed")).toBeTruthy()
  })

  const SUMMARY = "## What changed\n\nFailed logins say why."
  const merged = "factory: wave a was merged  id 11111111  merged  2/2 done  $1.50"
  const prompt = (itemId: string): ThreadItem => ({ kind: "user", itemId, text: "Go", images: [], contextLabels: [] })

  it("shows a merged wave's summary without a click while the rest stays folded", () => {
    const items = [
      prompt("u1"),
      notice("n1", "factory: task b is blocked  id 22222222  blocked\n  why: gates failed"),
      notice("n2", `${merged}\n${SUMMARY}\n  details: waves.get id=11111111`),
    ]
    const { rerender } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(screen.getByRole("heading", { name: "What changed" })).toBeTruthy()
    expect(screen.queryByText("gates failed")).toBeNull()

    rerender(<ThreadTranscript transcript={transcriptOf([...items, prompt("u2")])} fileLinks={fileLinks} />)
    expect(screen.getAllByRole("heading", { name: "What changed" })).toHaveLength(1)
    expect(screen.queryByText("gates failed")).toBeNull()
  })

  it("keeps the notice being read open when the next one joins its row", () => {
    const first: ThreadItem[] = [
      { kind: "user", itemId: "u1", text: "Go", images: [], contextLabels: [] },
      notice("n1", "factory: task b is blocked  id 22222222  blocked\n  why: gates failed"),
    ]
    const { rerender } = render(<ThreadTranscript transcript={transcriptOf(first)} fileLinks={fileLinks} />)
    fireEvent.click(screen.getByRole("button", { name: "task b is blocked" }))
    expect(screen.getByText("gates failed")).toBeTruthy()

    rerender(<ThreadTranscript transcript={transcriptOf([...first, notice("n2", "factory: wave a was merged  id 11111111")])} fileLinks={fileLinks} />)
    expect(screen.getByRole("button", { name: "2 factory updates · task b is blocked" }).getAttribute("aria-expanded")).toBe("true")
    expect(screen.getByText("gates failed")).toBeTruthy()
  })
})

it("shows a message of another agent as its sender, expanding to its Markdown without the heading of ids", () => {
  const text = 'Message 5889e145 from Docs & Comments (99750016-d8d9) in pool "sessions":\n\nAgreed to `code-cleanup`.\n\n- first point'
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u1", text: "Go", images: [], contextLabels: [] },
    { kind: "contextInjected", itemId: "m1", text, summary: "Message from Docs & Comments (99750016-d8d9): Agreed", outcome: "info", source: { kind: "toolServer", server: "gigachad" } },
  ]
  render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)

  fireEvent.click(screen.getByRole("button", { name: "Message from Docs & Comments" }))

  expect(screen.getByText("code-cleanup").tagName).toBe("CODE")
  expect(screen.getByText("first point").closest("li")).not.toBeNull()
  expect(screen.queryByText(/5889e145/)).toBeNull()
})

describe("an ended background process's row", () => {
  const OUTPUT = "finished"

  type InjectedItem = Extract<ThreadItem, { kind: "contextInjected" }>

  const processEnded = (processExit?: InjectedItem["processExit"]): InjectedItem => ({
    kind: "contextInjected", itemId: "injected", text: "Background process agent-sleep exited 0.", summary: "agent-sleep exited 0",
    outcome: processExit?.exit === "0" || processExit === undefined ? "success" : "error", source: { kind: "process", name: "agent-sleep" },
    ...(processExit && { processExit }),
  })

  function renderTurnWith(item: ThreadItem) {
    const items: ThreadItem[] = [
      { kind: "user", itemId: "u1", text: "Run sleep", images: [], contextLabels: [] },
      { kind: "assistant", itemId: "a1", text: "Started it." },
      item,
    ]
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
  }

  it("names the process and its end inside the turn's card, collapsed, and expands to the output", () => {
    renderTurnWith(processEnded({ process: "agent-sleep", exit: "0", output: OUTPUT }))

    const row = screen.getByRole("button", { name: "agent-sleep · finished" })
    expect(row.closest("[data-turn-key='u1'] .gc-turn-surface")).not.toBeNull()
    expect(row.getAttribute("aria-expanded")).toBe("false")
    expect(screen.queryByText(OUTPUT)).toBeNull()

    fireEvent.click(row)

    expect(screen.getByText(OUTPUT)).toBeTruthy()
  })

  it.each([
    { exit: "2", label: "agent-sleep · failed, exit code 2" },
    { exit: "lost", label: "agent-sleep · lost, no exit code" },
  ])("words an exit $exit as \"$label\"", ({ exit, label }) => {
    renderTurnWith(processEnded({ process: "agent-sleep", exit, output: OUTPUT }))

    expect(screen.getByRole("button", { name: label })).toBeTruthy()
  })

  it("shows the line without anything to expand when no output part was paired", () => {
    renderTurnWith(processEnded())

    expect(screen.getByText("agent-sleep · finished")).toBeTruthy()
    expect(screen.queryByRole("button", { name: /agent-sleep/ })).toBeNull()
  })
})

describe("ThreadTranscript image preview", () => {
  it("walks from a tool's image back to an earlier sent one with the arrows, past plot images", () => {
    const image = (name: string) => ({ url: `data:image/png;base64,${name}`, mimeType: "image/png" })
    const shot = (callId: string, toolName: string, name: string): ThreadItem =>
      ({ kind: "toolCall", itemId: callId, callId, toolName, args: {}, result: { content: "", isError: false, images: [image(name)] } })
    render(<ThreadTranscript fileLinks={fileLinks} transcript={transcriptOf([
      { kind: "user", itemId: "u0", text: "Look", images: [image("sent")], contextLabels: [] },
      shot("plot", "show_plot", "plot"),
      { kind: "user", itemId: "u1", text: "Again", images: [], contextLabels: [] },
      shot("shot", "browser", "screenshot"),
    ])} />)

    fireEvent.click(screen.getByRole("button", { name: "browser-1" }))
    fireEvent.keyDown(document.body, { key: "ArrowLeft" })

    expect(screen.getByRole("dialog").querySelector("img")?.getAttribute("src")).toBe(image("sent").url)
  })
})
