// Speech input: cuts the microphone stream at pauses and transcribes each segment once.
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { transcribeDictation } from "@/lib/client"

// voxtype reads 16 kHz mono WAV, so the browser records exactly that and the backend needs no converter
const SAMPLE_RATE = 16000
const BLOCK_SAMPLES = 2048 // 128 ms
const PAUSE_BLOCKS = 5 // ~0.6 s of silence closes a segment
const PREROLL_BLOCKS = 2 // Silence kept before speech, so its first sound is not clipped
const MIN_SPEECH_BLOCKS = 3 // Shorter noise bursts are dropped, not transcribed
const MAX_SEGMENT_BLOCKS = Math.round((25 * SAMPLE_RATE) / BLOCK_SAMPLES) // Speech without pauses is cut every 25 s
// voxtype has no streaming input: the open segment is re-transcribed at this pace
const PREVIEW_INTERVAL_MS = 1000

// Runs in the browser's audio thread, which loads its code from a URL of its own
const BLOCK_RECORDER_SOURCE = `
  registerProcessor("block-recorder", class extends AudioWorkletProcessor {
    block = new Float32Array(${BLOCK_SAMPLES})
    filled = 0
    process([[samples]]) {
      for (const sample of samples ?? []) {
        this.block[this.filled++] = sample
        if (this.filled < this.block.length) continue
        this.port.postMessage(this.block)
        this.block = new Float32Array(${BLOCK_SAMPLES})
        this.filled = 0
      }
      return true
    }
  })
`

/** Records `stream` in blocks of `BLOCK_SAMPLES` mono samples, each a message of the answered port. */
async function openMicrophoneBlocks(context: AudioContext, stream: MediaStream): Promise<MessagePort> {
  const moduleUrl = URL.createObjectURL(new Blob([BLOCK_RECORDER_SOURCE], { type: "text/javascript" }))
  try {
    await context.audioWorklet.addModule(moduleUrl)
  } finally {
    URL.revokeObjectURL(moduleUrl)
  }
  const recorder = new AudioWorkletNode(context, "block-recorder", { channelCount: 1, channelCountMode: "explicit" })
  context.createMediaStreamSource(stream).connect(recorder)
  recorder.connect(context.destination)
  return recorder.port
}

/** 16-bit PCM WAV of mono `chunks`. */
export function encodeWav(chunks: Float32Array[], sampleRate: number): Blob {
  const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0)
  const view = new DataView(new ArrayBuffer(44 + length * 2))
  const ascii = (offset: number, text: string) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)) }
  ascii(0, "RIFF"); view.setUint32(4, 36 + length * 2, true); ascii(8, "WAVE")
  ascii(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true)
  ascii(36, "data"); view.setUint32(40, length * 2, true)
  let offset = 44
  for (const chunk of chunks) for (const sample of chunk) {
    const clamped = Math.max(-1, Math.min(1, sample))
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true)
    offset += 2
  }
  return new Blob([view], { type: "audio/wav" })
}

/**
 * Cuts the microphone stream into segments at speech pauses, so each segment is transcribed once and its text stays.
 * Speech is a block louder than four times the noise floor, which follows the quietest recent level.
 */
export class Segmenter {
  private blocks: Float32Array[] = []
  private speechBlocks = 0
  private silentBlocks = 0
  private floor = Infinity

  /** Add one block; answers the segment it closes, if any. */
  push(block: Float32Array): Float32Array[] | null {
    let energy = 0
    for (const sample of block) energy += sample * sample
    const level = Math.sqrt(energy / block.length)
    this.floor = Math.min(level, this.floor * 1.02)
    const isSpeech = level > Math.max(0.002, this.floor * 4)
    this.blocks.push(block)
    if (!this.speechBlocks && !isSpeech) {
      if (this.blocks.length > PREROLL_BLOCKS) this.blocks.shift()
      return null
    }
    if (isSpeech) { this.speechBlocks++; this.silentBlocks = 0 } else this.silentBlocks++
    if (this.silentBlocks >= PAUSE_BLOCKS && this.speechBlocks < MIN_SPEECH_BLOCKS) { this.reset(); return null }
    if (this.silentBlocks >= PAUSE_BLOCKS || this.blocks.length >= MAX_SEGMENT_BLOCKS) return this.flush()
    return null
  }

  /** The open segment, empty before speech. */
  get open(): Float32Array[] { return this.speechBlocks ? this.blocks : [] }

  /** Close the open segment: answers it when it holds speech. */
  flush(): Float32Array[] | null {
    const segment = this.speechBlocks >= MIN_SPEECH_BLOCKS ? this.blocks : null
    this.reset()
    return segment
  }

  private reset() {
    this.blocks = []
    this.speechBlocks = 0
    this.silentBlocks = 0
  }
}

const wordKey = (word: string) => word.toLowerCase().replace(/[^\p{L}\p{N}']/gu, "")

/**
 * Local agreement: the words two consecutive transcripts share from the start are settled and never change again.
 * Answers the settled words (growing only) and the tentative rest of `next`.
 */
export function agree(settled: string[], previous: string[], next: string[]): { settled: string[]; tentative: string[] } {
  let shared = 0
  while (shared < previous.length && shared < next.length && wordKey(previous[shared]) === wordKey(next[shared])) shared++
  const extendsSettled = settled.every((word, i) => i < next.length && wordKey(word) === wordKey(next[i]))
  const grown = extendsSettled && shared > settled.length ? [...settled, ...next.slice(settled.length, shared)] : settled
  return { settled: grown, tentative: next.slice(grown.length) }
}

/** What the preview shows: `settled` stays as it is, `tentative` may still change. */
export interface DictationPreview {
  settled: string
  tentative: string
}

interface Recording {
  stream: MediaStream
  context: AudioContext
  segmenter: Segmenter
  previewTimer: number
  // Text per closed segment: its open-segment preview until its own transcription answers
  segments: string[]
  pending: Promise<void>[]
  failed: boolean
  // The open segment's agreement state; `openId` drops answers for a segment that has closed since
  openId: number
  settled: string[]
  previous: string[]
  tentative: string[]
}

function release(recording: Recording) {
  window.clearInterval(recording.previewTimer)
  recording.stream.getTracks().forEach((track) => track.stop())
  void recording.context.close()
}

function words(text: string): string[] {
  return text.split(/\s+/).filter(Boolean)
}

/**
 * Dictate into `text` through the backend's voxtype.
 *
 * - Recording runs until toggled off, `preview` meanwhile streams the transcript
 * - Each pause closes a segment that is transcribed once; its text is final
 * - On stop the last segment is transcribed and all segments are appended to `text`, then `onResult` runs
 */
export function useSpeechInput(text: string, setText: (text: string) => void, onResult?: () => void) {
  const [isListening, setIsListening] = useState(false)
  const [isTranscribing, setIsTranscribing] = useState(false)
  const [preview, setPreview] = useState<DictationPreview>({ settled: "", tentative: "" })
  const recordingRef = useRef<Recording | null>(null)
  // Mirror of `text` so the transcript lands on the latest value, typed edits during dictation included
  const textRef = useRef(text)
  useEffect(() => { textRef.current = text }, [text])

  const isStartingRef = useRef(false)
  const isMountedRef = useRef(false)

  // Unmounting mid-recording frees the microphone; `start` frees one that is granted only afterwards
  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      if (recordingRef.current) release(recordingRef.current)
    }
  }, [])

  const show = useCallback((recording: Recording) => {
    setPreview({
      settled: [...recording.segments, ...recording.settled].filter(Boolean).join(" "),
      tentative: recording.tentative.join(" "),
    })
  }, [])

  /** Close a segment: its preview stands in until its own transcription answers. */
  const closeSegment = useCallback((recording: Recording, blocks: Float32Array[]) => {
    const index = recording.segments.push([...recording.settled, ...recording.tentative].join(" ")) - 1
    recording.openId++
    recording.settled = []
    recording.previous = []
    recording.tentative = []
    recording.pending.push(transcribeDictation(encodeWav(blocks, SAMPLE_RATE))
      .then((spoken) => { recording.segments[index] = spoken })
      .catch(() => { recording.failed = true })
      .finally(() => { if (recordingRef.current === recording) show(recording) }))
    show(recording)
  }, [show])

  const stop = useCallback(async () => {
    const recording = recordingRef.current
    if (!recording) return
    recordingRef.current = null
    release(recording)
    const last = recording.segmenter.flush()
    if (last) closeSegment(recording, last)
    setIsListening(false)
    setIsTranscribing(true)
    await Promise.all(recording.pending)
    const spoken = recording.segments.filter(Boolean).join(" ")
    if (spoken) {
      const current = textRef.current.trim()
      setText(current ? `${current} ${spoken}` : spoken)
      onResult?.()
    }
    if (recording.failed) alert("Dictation failed for part of the recording: its preview text was kept.")
    setIsTranscribing(false)
    setPreview({ settled: "", tentative: "" })
  }, [closeSegment, setText, onResult])

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) { alert("Voice input needs a secure context with microphone access."); return }
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } })
    } catch {
      if (isMountedRef.current) alert("Microphone access was denied.")
      return
    }
    if (!isMountedRef.current) {
      stream.getTracks().forEach((track) => track.stop())
      return
    }
    const context = new AudioContext({ sampleRate: SAMPLE_RATE })
    const recording: Recording = {
      stream, context, segmenter: new Segmenter(), previewTimer: 0, segments: [], pending: [], failed: false,
      openId: 0, settled: [], previous: [], tentative: [],
    }
    const microphoneBlocks = await openMicrophoneBlocks(context, stream).catch(() => null)
    if (!microphoneBlocks || !isMountedRef.current) {
      release(recording)
      if (isMountedRef.current) alert("Voice input could not be started.")
      return
    }
    microphoneBlocks.onmessage = ({ data: block }: MessageEvent<Float32Array>) => {
      if (recordingRef.current !== recording) return
      const closed = recording.segmenter.push(block)
      if (closed) closeSegment(recording, closed)
    }

    // One preview request at a time: a slow answer skips ticks instead of queueing them
    let previewing = false
    let previewedBlocks = 0
    recording.previewTimer = window.setInterval(() => {
      const open = recording.segmenter.open
      if (previewing || !open.length || open.length === previewedBlocks) return
      previewing = true
      previewedBlocks = open.length
      const openId = recording.openId
      transcribeDictation(encodeWav(open.slice(), SAMPLE_RATE))
        .then((spoken) => {
          if (recordingRef.current !== recording || recording.openId !== openId) return
          const next = words(spoken)
          Object.assign(recording, agree(recording.settled, recording.previous, next), { previous: next })
          show(recording)
        })
        .catch(() => {}) // A failed preview is replaced by the next one
        .finally(() => { previewing = false })
    }, PREVIEW_INTERVAL_MS)

    recordingRef.current = recording
    setPreview({ settled: "", tentative: "" })
    setIsListening(true)
  }, [closeSegment, show])

  const toggleListening = useCallback(async () => {
    if (recordingRef.current) { await stop(); return }
    if (isTranscribing || isStartingRef.current) return
    isStartingRef.current = true
    try { await start() } finally { isStartingRef.current = false }
  }, [isTranscribing, start, stop])

  return { isListening, isTranscribing, preview, toggleListening }
}
