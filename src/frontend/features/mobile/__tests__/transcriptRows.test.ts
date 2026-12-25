// The phone's rows of a transcript, and the documents its workbench list shows of a folder of LaTeX files.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import type { ThreadItem } from "@/lib/client"
import { transcriptRows } from "../thread/transcriptRows"
import { texEntriesOf } from "../workbench/WorkbenchList"

const item = (itemId: string, fields: object) => ({ itemId, ...fields }) as unknown as ThreadItem
const call = (id: string) => item(id, { kind: "toolCall", toolName: "bash", args: {} })
const thought = (id: string) => item(id, { kind: "reasoning", text: "hm" })
const reply = (id: string) => item(id, { kind: "assistant", text: "Done" })

describe("transcriptRows", () => {
  it("makes one row of consecutive tool calls and thoughts, split by what was said", () => {
    const rows = transcriptRows([thought("1"), call("2"), reply("3"), call("4")])
    expect(rows.map((row) => (row.kind === "steps" ? row.steps.map((step) => step.itemId) : row.key))).toEqual([["1", "2"], "3", ["4"]])
  })

  it("does not let a harness record the phone hides split a run", () => {
    const hidden = item("2", { kind: "harness", type: "custom/state", payload: { display: false, content: "x" } })
    expect(transcriptRows([call("1"), hidden, call("3")])).toHaveLength(1)
  })
})

describe("texEntriesOf", () => {
  it("lists each main.tex and loose sources, not the parts beside a main.tex", () => {
    const paths = ["/p/talk/main.tex", "/p/talk/sections/a.tex", "/p/loose.tex", "/p/readme.md", "/other/main.tex"]
    expect(texEntriesOf(paths, "/p").map((entry) => entry.name)).toEqual(["loose.tex", "talk/main.tex"])
  })
})
