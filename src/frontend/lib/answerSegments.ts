/**
 * Splits a chat answer into its reasoning and its text, in the order the model wrote them.
 * - The backend writes one `<thought>` block per model round (`src/lib/assistant/toolcalling.py`); one without its end is still being thought
 * - Order matters: the chat search counts hits in the raw answer, `ChatContainer` looks them up in document order
 * - Segments are only appended to or grown while an answer streams, so their index is a stable key
 */
import { PREVIEW_HEAD_CHARS, previewHead } from "@gigachad/chat-ui"

const REASONING_START = "<thought>\n"
const REASONING_END = "\n</thought>"

export interface AnswerSegment {
  kind: "reasoning" | "text"
  text: string
  /** Reasoning whose end is not written yet: always the last segment. */
  isUnfinished: boolean
}

/** `text` without the beginning of `tag` it ends in: the stream hands out tags in pieces. */
function withoutPartialTag(text: string, tag: string): string {
  for (let length = Math.min(tag.length - 1, text.length); length > 0; length--) {
    if (text.endsWith(tag.slice(0, length))) return text.slice(0, -length)
  }
  return text
}

/** The answer's segments, never empty ones; reasoning blocks with nothing between them are one segment. */
export function splitAnswer(content: string, isStreaming = false): AnswerSegment[] {
  const segments: AnswerSegment[] = []
  const add = (kind: AnswerSegment["kind"], raw: string, isUnfinished = false) => {
    const text = raw.trim()
    if (!text) return
    const last = segments.at(-1)
    if (last?.kind === kind) segments[segments.length - 1] = { kind, text: `${last.text}\n\n${text}`, isUnfinished }
    else segments.push({ kind, text, isUnfinished })
  }
  const unendedText = (from: number, nextTag: string) => (isStreaming ? withoutPartialTag(content.slice(from), nextTag) : content.slice(from))

  let position = 0
  for (let start = content.indexOf(REASONING_START); start !== -1; start = content.indexOf(REASONING_START, position)) {
    add("text", content.slice(position, start))
    const reasoningStart = start + REASONING_START.length
    const reasoningEnd = content.indexOf(REASONING_END, reasoningStart)
    if (reasoningEnd === -1) {
      add("reasoning", unendedText(reasoningStart, REASONING_END), true)
      return segments
    }
    add("reasoning", content.slice(reasoningStart, reasoningEnd))
    position = reasoningEnd + REASONING_END.length
  }

  const tail = unendedText(position, REASONING_START)
  // Untrimmed: leading spaces of an answer without reasoning are markdown
  if (position === 0) return tail ? [{ kind: "text", text: tail, isUnfinished: false }] : []
  add("text", tail)
  return segments
}

/** The first segments, up to a collapsed card's share of answer text; reasoning does not count. */
export function segmentsHead(segments: readonly AnswerSegment[]): AnswerSegment[] {
  const head: AnswerSegment[] = []
  let remainingChars = PREVIEW_HEAD_CHARS
  for (const segment of segments) {
    if (remainingChars <= 0) break
    if (segment.kind === "reasoning") {
      head.push(segment)
      continue
    }
    const text = previewHead(segment.text, remainingChars)
    head.push({ ...segment, text })
    remainingChars -= text.length
  }
  return head
}

/** The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too. */
export function answerText(content: string, isStreaming = false): string {
  return splitAnswer(content, isStreaming).filter((segment) => segment.kind === "text").map((segment) => segment.text).join("\n\n")
}

/** `content` followed by `line` as answer text: reasoning that was cut off ends first, else the line would count as reasoning. */
export function appendAnswerLine(content: string, line: string): string {
  // By the tags, not by the segments: a block without text yet has no segment
  const start = content.lastIndexOf(REASONING_START)
  const isReasoningOpen = start !== -1 && content.indexOf(REASONING_END, start + REASONING_START.length) === -1
  return `${content}${isReasoningOpen ? REASONING_END : ""}\n\n${line}`
}
