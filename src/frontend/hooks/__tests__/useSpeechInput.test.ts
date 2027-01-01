// How speech input cuts sound into segments, which words two passes agree on, the wait for the microphone and where the transcript goes.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { agree, Segmenter, useSpeechInput } from "../useSpeechInput"

vi.mock("@/lib/client", () => ({ transcribeDictation: () => Promise.resolve("spoken words") }))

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

describe("waiting for the microphone", () => {
  const stopTrack = vi.fn()
  const getUserMedia = vi.fn<() => Promise<MediaStream>>()
  const createAudioContext = vi.fn()
  let grantMicrophone: () => void

  class FakeAudioContext {
    destination = {}
    constructor() { createAudioContext() }
    audioWorklet = { addModule: () => Promise.resolve() }
    createMediaStreamSource() { return { connect: vi.fn() } }
    close() { return Promise.resolve() }
  }

  let microphonePort: { onmessage?: (message: { data: Float32Array }) => void }

  class FakeAudioWorkletNode {
    port = microphonePort
    connect() {}
  }

  beforeEach(() => {
    microphonePort = {}
    const stream = { getTracks: () => [{ stop: stopTrack }] } as unknown as MediaStream
    const microphone = Promise.withResolvers<MediaStream>()
    getUserMedia.mockReturnValue(microphone.promise)
    grantMicrophone = () => microphone.resolve(stream)
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } })
    vi.stubGlobal("AudioContext", FakeAudioContext)
    vi.stubGlobal("AudioWorkletNode", FakeAudioWorkletNode)
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:block-recorder")
    vi.spyOn(URL, "revokeObjectURL").mockReturnValue()
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.clearAllMocks()
  })

  it("asks for it once when toggled twice before it answers", async () => {
    const { result, unmount } = renderHook(() => useSpeechInput("", vi.fn()))

    await act(async () => {
      const toggles = [result.current.toggleListening(), result.current.toggleListening()]
      grantMicrophone()
      await Promise.all(toggles)
    })

    expect(getUserMedia).toHaveBeenCalledOnce()
    expect(result.current.isListening).toBe(true)
    unmount()
  })

  it("appends the transcript to the text as it is when dictation stops", async () => {
    let draft = "drawn"
    const setText = vi.fn()
    const { result, unmount } = renderHook(() => useSpeechInput(() => draft, setText))
    await act(async () => {
      const toggle = result.current.toggleListening()
      grantMicrophone()
      await toggle
    })
    for (const level of [0.001, 0.2, 0.2, 0.2]) microphonePort.onmessage!({ data: block(level) })

    draft = "drawn and typed"
    await act(() => result.current.toggleListening())

    expect(setText).toHaveBeenCalledExactlyOnceWith("drawn and typed spoken words")
    unmount()
  })

  it("turns it off and records nothing when unmounted before it answers", async () => {
    const { result, unmount } = renderHook(() => useSpeechInput("", vi.fn()))

    const toggle = result.current.toggleListening()
    unmount()
    grantMicrophone()
    await toggle

    expect(stopTrack).toHaveBeenCalledOnce()
    expect(createAudioContext).not.toHaveBeenCalled()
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
