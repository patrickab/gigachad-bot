import { describe, expect, it } from "vitest"
import { fileViewerRawUrl } from "@/lib/backend/urls"
import { deckFrames, frameStep, slideVideos, videoSrcOf, type DeckEmbed } from "../slideEmbeds"

const embed = (page: number, url: string): DeckEmbed => ({ url, page, left: 0, top: 0, width: 1, height: 1 })

describe("deckFrames", () => {
  it("shares one frame between consecutive pages with the same address, a gap or another address starts a new one", () => {
    const frames = deckFrames([embed(5, "a"), embed(2, "a"), embed(3, "a"), embed(3, "b"), embed(4, "b"), embed(4, "c")])
    expect(frames.map(({ key, pages }) => [key, pages.map(({ page }) => page)])).toEqual([
      ["2 a", [2, 3]],
      ["3 b", [3, 4]],
      ["4 c", [4]],
      ["5 a", [5]],
    ])
  })

  it("names the shown page's step within its frame, -1 off its pages", () => {
    const [frame] = deckFrames([embed(7, "a"), embed(8, "a"), embed(9, "a")])
    expect([6, 7, 8, 9, 10].map((page) => frameStep(frame, page))).toEqual([-1, 0, 1, 2, -1])
  })
})

describe("slideVideos", () => {
  it("takes a page's video links over their rectangles and leaves embeds, other links and non-links alone", () => {
    const videos = slideVideos([
      { subtype: "Link", unsafeUrl: "videos/clip.mp4", rect: [40, 9, 120, 54] },
      { subtype: "Link", unsafeUrl: "https://cdn.example/clip.mp4?embed=1", rect: [0, 0, 10, 10] },
      { subtype: "Link", url: "https://arxiv.org/abs/2605.15284", rect: [0, 0, 10, 10] },
      { subtype: "Text" },
    ], [0, 0, 160, 90])
    expect(videos).toEqual([{ url: "videos/clip.mp4", left: 0.25, top: 0.4, width: 0.5, height: 0.5 }])
  })
})

describe("videoSrcOf", () => {
  const pdfUrl = fileViewerRawUrl("/decks/midterm/.latex-build/main.ab12cd.view.pdf")
  const videoSrc = videoSrcOf(pdfUrl)

  it("resolves a relative clip against the deck's folder, the one the build runs in, and flattens . and ..", () => {
    expect(videoSrc("videos/clip.mp4")).toBe(fileViewerRawUrl("/decks/midterm/videos/clip.mp4"))
    expect(videoSrc("./clips/../videos/clip.webm")).toBe(fileViewerRawUrl("/decks/midterm/videos/clip.webm"))
  })

  it("passes an absolute address through as it is", () => {
    expect(videoSrc("https://cdn.example/clip.mp4")).toBe("https://cdn.example/clip.mp4")
  })

  it("is null while the pdfUrl carries no path", () => {
    expect(videoSrcOf("/deck.pdf")("videos/clip.mp4")).toBeNull()
  })
})
