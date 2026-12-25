import { describe, expect, it } from "vitest"
import { offScreenStyle } from "@/features/editor/diff/FileSection"

const UNIFIED = { lineCount: 239, split: false, hasNotes: false }

describe("offScreenStyle", () => {
  it("skips a unified section off screen and reserves header, list padding and line heights", () => {
    expect(offScreenStyle(UNIFIED)).toEqual({ contentVisibility: "auto", containIntrinsicBlockSize: "auto 4829px" })
  })

  it.each([
    ["a split section, whose lines wrap", { ...UNIFIED, split: true }],
    ["a section without lines", { ...UNIFIED, lineCount: null }],
    ["a section with review notes, whose heights are unknown", { ...UNIFIED, hasNotes: true }],
  ])("leaves %s unstyled", (_, section) => {
    expect(offScreenStyle(section)).toBeUndefined()
  })
})
