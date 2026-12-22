// An ended background process in a thread's transcript: one row inside the turn card it happened in, naming the process and
// how it ended, collapsed at first and expanding to the output only people see.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import type { ThreadItem, Transcript } from "@/lib/client"
import { ThreadTranscript } from "../ThreadTranscript"

const fileLinks = { base: "/repo", open: () => {} }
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
  const transcript: Transcript = { items, streaming: null, status: "idle", dialog: null }
  render(<ThreadTranscript transcript={transcript} fileLinks={fileLinks} />)
}

afterEach(cleanup)

describe("an ended background process's row", () => {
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
