import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import "../SubagentMessages"
import { renderCustomMessageItem } from "./customMessageItem"
import type { CustomMessage } from "../types"

const show = (message: CustomMessage) => render(<>{renderCustomMessageItem(message, () => <p>raw text</p>)}</>)

describe("subagent message cards", () => {
  it("folds an intercom message to its sender and first line", () => {
    show({
      role: "custom", customType: "intercom_message", display: true, timestamp: 1,
      content: "**From subagent-control** (/x)\n\nlong raw text",
      details: { from: { name: "subagent-control" }, message: { content: { text: "Subagent needs attention: worker\nRun: 1" } } },
    })
    expect(screen.getByText("subagent-control")).toBeInTheDocument()
    expect(screen.getByText("Subagent needs attention: worker")).toBeInTheDocument()
    expect(screen.queryByText(/long raw text/)).toBeNull()
  })
})
