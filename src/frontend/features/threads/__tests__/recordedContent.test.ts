// @vitest-environment node
// What the performance records of a thread count, the same for desktop and phone.
import { describe, expect, it } from "vitest"
import { AT } from "@/__tests__/threadFixtures"
import type { LiveThreadState, PendingMessage, ThreadItem } from "@/lib/client"
import { selectHasOutput, selectMessageCount, selectOwnMessage } from "../recordedContent"

const itemOf = (kind: ThreadItem["kind"], text = "") => ({ kind, itemId: `${kind}-1`, text }) as ThreadItem
const QUESTION = itemOf("user", "List the folder")
const TOOL_CALL = itemOf("toolCall")

interface Shown {
  items: ThreadItem[]
  streaming?: ThreadItem | null
  pending?: PendingMessage[]
}

function stateOf({ items, streaming = null, pending = [] }: Shown): LiveThreadState {
  return { thread: { transcript: { items, streaming }, pending } } as unknown as LiveThreadState
}

describe("recorded content of a thread", () => {
  it("counts messages, not tool calls", () => {
    expect(selectMessageCount(stateOf({ items: [QUESTION, TOOL_CALL, itemOf("assistant", "Done")] }))).toBe(2)
  })

  it("takes a message the agent has not read yet as the user's newest", () => {
    const pending: PendingMessage[] = [{ id: "p1", delivery: "queue", text: "And now?", at: AT }]
    expect(selectOwnMessage(stateOf({ items: [QUESTION], pending }))).toBe("p1")
  })

  it.each([
    { output: "nothing", streaming: null, hasOutput: false },
    { output: "blank text", streaming: itemOf("assistant", " \n"), hasOutput: false },
    { output: "text", streaming: itemOf("assistant", "Done"), hasOutput: true },
    { output: "a tool call", streaming: TOOL_CALL, hasOutput: true },
  ])("takes $output streamed after the question as output: $hasOutput", ({ streaming, hasOutput }) => {
    expect(selectHasOutput(stateOf({ items: [QUESTION], streaming }))).toBe(hasOutput)
  })
})
