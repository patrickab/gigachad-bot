// How speech input cuts sound into segments and which words two passes agree on.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { agree, Segmenter } from "../useSpeechInput"

const block = (level: number) => new Float32Array(2048).fill(level)
const feed = (segmenter: Segmenter, levels: number[]) => levels.map((level) => segmenter.push(block(level))).filter(Boolean)

describe("Segmenter", () => {
  it("closes a segment at a pause after speech, with a little silence before the speech", () => {
    const segmenter = new Segmenter()
    const closed = feed(segmenter, [0.001, 0.001, 0.001, 0.2, 0.2, 0.2, 0.2, 0.001, 0.001, 0.001, 0.001, 0.001])

    expect(closed).toHaveLength(1)
    // Two blocks of pre-roll, four of speech, five of pause
    expect(closed[0]).toHaveLength(11)
    expect(segmenter.open).toHaveLength(0)
  })

  it("drops a noise burst too short to be speech", () => {
    const segmenter = new Segmenter()

    expect(feed(segmenter, [0.001, 0.001, 0.2, 0.001, 0.001, 0.001, 0.001, 0.001])).toHaveLength(0)
    expect(segmenter.flush()).toBeNull()
  })

  it("hands out the unfinished segment on flush", () => {
    const segmenter = new Segmenter()
    feed(segmenter, [0.001, 0.2, 0.2, 0.2])

    expect(segmenter.flush()).toHaveLength(4)
  })
})

describe("agree", () => {
  it("settles the words two transcripts share and keeps the rest tentative", () => {
    expect(agree([], ["the", "quick", "brow"], ["The", "quick", "brown", "fox"]))
      .toEqual({ settled: ["The", "quick"], tentative: ["brown", "fox"] })
  })

  it("never changes settled words when a later transcript rewrites them", () => {
    const result = agree(["the", "quick"], ["the", "quick", "brown"], ["a", "quick", "brown", "fox"])

    expect(result.settled).toEqual(["the", "quick"])
  })
})
