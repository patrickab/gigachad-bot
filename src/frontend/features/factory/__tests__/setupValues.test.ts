// Tests of the setup form's values: commands as lines and back, and what a changed field sends.
import { describe, expect, it } from "vitest"
import type { ConfigForm, ShownField } from "@/lib/domain/factory"
import { commandLines, parseCommandLines } from "@/features/factory/panel/setup/commandLines"
import { changeOf, isTooComplex, shownInput } from "@/features/factory/panel/setup/setupValues"

const field = (control: ShownField["control"], path: string[], fallback: unknown = null): ShownField =>
  ({ path, control, default: fallback, title: "Title", help: "Help", group: "Other" as ShownField["group"] })
const form = (values: Record<string, unknown>, sections: Record<string, string> = {}) => ({ values, sections }) as unknown as ConfigForm

describe("commands as lines", () => {
  it("come back as the same words, quotes, spaces and empty words included", () => {
    const commands = [["uv", "sync"], ["bash", "-c", "a && b 'c' \"d\" \\e"], ["echo", ""]]
    expect(parseCommandLines(commandLines(commands)!)).toEqual(commands)
  })

  it("refuse an open quote and leave an argument of several lines to the file", () => {
    expect(() => parseCommandLines("echo 'open")).toThrow("A quote is not closed")
    expect(commandLines([["bash", "-c", "a\nb"]])).toBeNull()
    expect(isTooComplex(field("commands", ["gates"]), [["bash", "-c", "a\nb"]])).toBe(true)
  })
})

describe("a field", () => {
  it.each([[["npm run lint"]], [[null]], ["npm run lint"]])("leaves %j, which is no list of commands, to the file", (gates) => {
    expect(shownInput(form({ gates }), field("commands", ["gates"]))).toBe("")
    expect(isTooComplex(field("commands", ["gates"]), gates)).toBe(true)
  })

  it("shows commands the file does not set as an empty field", () => {
    expect(isTooComplex(field("commands", ["gates"]), undefined)).toBe(false)
  })

  it("shows the default of a switch the file does not set", () => {
    expect(shownInput(form({}), field("switch", ["push"], true))).toBe(true)
    expect(shownInput(form({ push: false }), field("switch", ["push"], true))).toBe(false)
  })

  it("shows a section with its comments", () => {
    expect(shownInput(form({ preview: {} }, { preview: "# why\nrun: x\n" }), field("yaml", ["preview"]))).toBe("# why\nrun: x\n")
  })

  it("takes its key out once emptied, and sends a number as one", () => {
    expect(changeOf(field("commands", ["gates"]), " \n")).toEqual({ path: ["gates"], value: null })
    expect(changeOf(field("number", ["settings", "maxRounds"]), "4")).toEqual({ path: ["settings", "maxRounds"], value: 4 })
  })
})
