/**
 * The `/btw` side questions of an agent thread shown by `BtwPanel` (`useThreadSideQuestion`).
 *
 * - Each side question is a hidden fork of the thread; its exchanges are the fork's user items starting with
 *   `SIDE_QUESTION_PREFIX` (so history the fork inherited never counts as one), each answered by the assistant text
 *   up to the next user item
 */
import type { ThreadSummary, Transcript } from "@/features/threads/types"

export type BtwStatus = "streaming" | "done" | "error" | "cancelled"

export interface BtwFollowUp { question: string; answer: string; status: BtwStatus; error?: string; createdAt: string }

export interface BtwThread {
  id: string
  question: string
  answer: string
  status: BtwStatus
  error?: string
  followUps: BtwFollowUp[]
  createdAt: string
}

/** The extension's commands: sent at once, also mid-run, never held, steered or queued. */
const BTW_COMMAND = /^\/btw(?:-(?:followup|cancel|dismiss|list|action))?(?:\s|$)/

export function isBtwCommand(text: string): boolean {
  return BTW_COMMAND.test(text)
}

/** Opens every side question and follow-up sent to a fork: marks it as one and keeps the fork from acting. */
export const SIDE_QUESTION_PREFIX = "[Side question: answer it without changing any files]\n"
const BTW_QUESTION = /^\/btw\s+([\s\S]*\S)/
const SIDE_QUESTION_FAILED = "The side question failed."

/** The question of a `/btw <question>` command; null for any other text, also the extension's `/btw-*` commands. */
export function parseSideQuestion(text: string): string | null {
  return BTW_QUESTION.exec(text.trim())?.[1] ?? null
}

export function sideQuestionText(question: string): string {
  return SIDE_QUESTION_PREFIX + question
}

interface Exchange { question: string; answer: string }

function exchangesOf(transcript: Transcript): Exchange[] {
  const exchanges: Exchange[] = []
  const appendAnswer = (text: string) => {
    const current = exchanges.at(-1)
    if (current) current.answer = current.answer ? `${current.answer}\n\n${text}` : text
  }
  for (const item of transcript.items) {
    if (item.kind === "user" && item.text.startsWith(SIDE_QUESTION_PREFIX)) {
      exchanges.push({ question: item.text.slice(SIDE_QUESTION_PREFIX.length), answer: "" })
    } else if (item.kind === "assistant") {
      appendAnswer(item.text)
    }
  }
  if (transcript.streaming?.kind === "assistant") appendAnswer(transcript.streaming.text)
  return exchanges
}

/**
 * A side-question fork as the panel shows it; null while it has nothing to show.
 *
 * - `askedQuestion` stands in while the transcript holds no exchange yet (just asked, not read yet)
 * - `failure` (the ask or a follow-up was refused) marks the newest exchange as failed
 */
export function sideQuestionThread(
  fork: ThreadSummary, transcript: Transcript | undefined, askedQuestion: string | undefined, failure: string | undefined,
): BtwThread | null {
  const read = transcript ? exchangesOf(transcript) : []
  const exchanges = read.length === 0 && askedQuestion !== undefined ? [{ question: askedQuestion, answer: "" }] : read
  const [first, ...followUps] = exchanges
  if (!first) return null
  const isRunning = transcript?.status === "running" || (read.length === 0 && failure === undefined)
  const hasFailed = failure !== undefined || transcript?.status === "failed"
  const status: BtwStatus = hasFailed ? "error" : isRunning ? "streaming" : "done"
  const error = hasFailed ? failure ?? SIDE_QUESTION_FAILED : undefined
  const lastIndex = followUps.length - 1
  return {
    id: fork.threadId,
    question: first.question,
    answer: first.answer,
    status,
    error,
    followUps: followUps.map((exchange, index) => ({
      ...exchange, status: index === lastIndex ? status : "done", error: index === lastIndex ? error : undefined, createdAt: fork.createdAt,
    })),
    createdAt: fork.createdAt,
  }
}
