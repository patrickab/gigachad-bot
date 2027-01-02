// The one-line summary of each memory tool's row, and the default row for a call that cannot be read.
import { expect, it } from "vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import "../MemoryTool"
import { renderToolCall } from "../renderers"

const showCall = (tool: string, args: Record<string, unknown>) =>
  render(<>{renderToolCall({ type: "toolCall", id: "c1", name: `mcp__gigachad__${tool}`, arguments: args }, undefined, () => "default row")}</>)

it.each([
  ["memory_tree", {}, "topics"],
  ["memory_read", { topics: ["inbox", "working_style"] }, "read · inbox, working_style"],
  ["memory_remember", { fact: "Likes tea", why: "asked" }, "saved · inbox"],
  ["memory_edit", { ops: [{ op: "move", topic: "inbox", to: "drinks", id: "f1" }, { op: "remove", topic: "inbox", id: "f2" }] }, "2 changes · inbox"],
])("sums up a %s call", (tool, args, summary) => {
  showCall(tool, args)
  expect(screen.getByText(summary)).toBeInTheDocument()
})

it("names each change of an edit", () => {
  showCall("memory_edit", { ops: [{ op: "move", topic: "inbox", to: "drinks", id: "f1" }, { op: "add", topic: "drinks", text: "Likes tea" }] })
  fireEvent.click(screen.getByRole("button", { name: /memory/ }))
  expect(screen.getByText("move · inbox → drinks")).toBeInTheDocument()
  expect(screen.getByText("add · drinks · Likes tea")).toBeInTheDocument()
})

it("shows a call it cannot read as any other tool's", () => {
  showCall("memory_edit", { ops: "all" })
  expect(screen.getByText("default row")).toBeInTheDocument()
})
