/** A memory library shows topics as cards in sections, finds them, and offers changes to a topic's facts. */
import { fireEvent, render, screen, within } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import type { TopicNode } from "@/lib/domain/memory"
import { EditableText } from "../EditableText"
import { MemoryLibrary, MemoryTopic } from "../MemoryLibrary"

vi.mock("@/contexts/UndoDeleteContext", () => ({ useUndoDelete: () => ({ schedule: vi.fn(), pending: () => false }) }))

const node = (path: string, descriptor: string, factCount: number, children: TopicNode[] = []): TopicNode => ({ path, descriptor, factCount, pinned: false, children })
vi.mock("@/lib/client", () => ({
  topicTree: async () => [node("coding", "How the user codes", 0, [node("coding/web_ui", "Interfaces", 2)]), node("working_style", "Collaboration", 1)],
  readTopic: async (path: string) => ({ path, descriptor: "Interfaces", pinned: false, facts: [{ id: "a1", text: "likes cards", at: "2026-01-01T00:00:00Z", by: "user", why: "told" }] }),
  editTopics: vi.fn(),
}))
const onOpen = vi.fn()
beforeEach(() => vi.clearAllMocks())

it("lists single topics first and a topic with subtopics as a section, and finds them", async () => {
  render(<MemoryLibrary isShown shownTopic="working_style" onOpen={onOpen} />)
  const coding = await screen.findByRole("region", { name: "Coding" })
  expect(within(coding).getByText("Web ui")).toBeTruthy()
  expect(screen.getAllByRole("button", { name: /^Open / })[0].getAttribute("aria-label")).toBe("Open working_style")
  expect(screen.getByRole("button", { current: true }).getAttribute("aria-label")).toBe("Open working_style")

  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "interf" } })
  expect(screen.queryByText("Working style")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Open coding/web_ui" }))
  expect(onOpen).toHaveBeenCalledWith("coding/web_ui")
})

it("shows a topic's facts with controls to change them", async () => {
  render(<MemoryTopic isShown topic="coding/web_ui" />)
  await screen.findByText("likes cards")
  expect(screen.getByRole("button", { name: "Delete fact" })).toBeTruthy()
  expect(screen.getByRole("button", { name: "New fact" })).toBeTruthy()
})

it("tells an edit's store the text the editing began with, also when an agent changed the fact meanwhile", () => {
  const onCommit = vi.fn()
  const { rerender } = render(<EditableText value="uses uv" label="Fact" onCommit={onCommit} />)
  fireEvent.click(screen.getByRole("button", { name: "Edit Fact" }))
  rerender(<EditableText value="uses pip" label="Fact" onCommit={onCommit} />)
  const field = screen.getByRole("textbox", { name: "Fact" })
  fireEvent.change(field, { target: { value: "uses uv always" } })
  fireEvent.keyDown(field, { key: "Enter" })
  expect(onCommit).toHaveBeenCalledExactlyOnceWith("uses uv always", "uses uv")
})
