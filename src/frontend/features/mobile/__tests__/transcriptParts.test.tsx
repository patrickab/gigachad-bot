// How the phone draws single transcript items: called skills, saved notes, live output and shortened context.
import { fireEvent, render, screen } from "@testing-library/react"
import { expect, it } from "vitest"
import type { ThreadItem } from "@/lib/client"
import { TranscriptItemView } from "../thread/transcriptParts"

const show = (item: ThreadItem, isThreadRunning = false) => render(<TranscriptItemView item={item} isThreadRunning={isThreadRunning} />)
const openRow = (name: RegExp) => fireEvent.click(screen.getByRole("button", { name }))

it("folds the text of a called skill and shows what the user typed", () => {
  const text = '<skill name="review" location="/skills/review">\nRead every file.\n</skill>\n\nlook at main.py'
  show({ kind: "user", itemId: "u", text, images: [], contextLabels: [] })
  expect(screen.getByText("look at main.py")).toBeTruthy()
  expect(screen.queryByText("Read every file.")).toBeNull()
  openRow(/review/)
  expect(screen.getByText("Read every file.")).toBeTruthy()
})

it("shows a saved note as a card instead of its JSON", () => {
  show({ kind: "uiPart", itemId: "n", callId: "n", tool: "zettelkasten_write", at: "2026-01-01T00:00:00Z", content: { name: "heat", title: "Heat flow", summary: "Why it spreads" } })
  expect(screen.getByText("Heat flow")).toBeTruthy()
  expect(screen.getByText("Why it spreads")).toBeTruthy()
})

it("shows what a running command printed so far", () => {
  show({ kind: "toolCall", itemId: "c", callId: "c", toolName: "bash", args: { command: "make" }, liveOutput: "compiling" }, true)
  openRow(/bash/)
  expect(screen.getByText("compiling")).toBeTruthy()
})

it.each<[string, ThreadItem]>([
  ["pruned", { kind: "contextPruned", itemId: "p", callIds: ["a", "b"], summary: "Kept fact", freedTokens: 1200 }],
  ["folded", { kind: "contextFolded", itemId: "f", fromItemId: "a", toItemId: "b", summary: "Kept fact", freedTokens: null, title: "Setup" }],
])("opens %s context to its summary", (name, item) => {
  show(item)
  openRow(new RegExp(name, "i"))
  expect(screen.getByText("Kept fact")).toBeTruthy()
})
