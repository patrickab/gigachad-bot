// The history a chat sends with its next message.
import { describe, expect, it } from "vitest"
import { buildHistory } from "../chatTurn"

describe("buildHistory", () => {
  it("sends answers without their reasoning, of every round, and leaves out an answer that is only reasoning", () => {
    const history = buildHistory([
      { role: "user", content: "what does <thought> mean?" },
      { role: "assistant", content: "<thought>\nfirst\n</thought>\n\nLooking it up.<thought>\nsecond\n</thought>\n\nA tag." },
      { role: "user", content: "and now?" },
      { role: "assistant", content: "<thought>\nstopped while thinking" },
      { role: "user", content: "go on" },
    ])

    expect(history.map((entry) => entry.role)).toEqual(["user", "assistant", "user", "user"])
    expect(history[0].content).toBe("what does <thought> mean?")
    expect(history[1].content).toContain("Looking it up.")
    expect(history[1].content).toContain("A tag.")
    expect(history[1].content).not.toMatch(/thought|first|second/)
  })
})
