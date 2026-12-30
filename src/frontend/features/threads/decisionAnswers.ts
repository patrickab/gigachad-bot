// How a picked option travels: as a line of the user's message, which the backend reads (`ANSWER_ARROW` in `session_log.py`).
import type { SessionDecision } from "@/lib/domain/threads"

const answerPrefix = ({ code, question }: SessionDecision): string => `${code} ${question} → `

export const optionCode = (index: number): string => `O${index + 1}`

/** The line that answers `decision` with its option at `index`. */
export const answerLine = (decision: SessionDecision, index: number): string => `${answerPrefix(decision)}${optionCode(index)} ${decision.options[index]}`

/** Whether `text` answers `decision`, whatever its option. */
export const isAnswerTo = (decision: SessionDecision, text: string): boolean => text.startsWith(answerPrefix(decision))

/** `draft` without its lines that answer `decision`; unchanged when it has none. */
export function withoutAnswer(draft: string, decision: SessionDecision): string {
  const lines = draft.split("\n")
  const others = lines.filter((line) => !isAnswerTo(decision, line))
  return others.length === lines.length ? draft : others.join("\n").trim()
}

/** `draft` with `decision` answered by the option at `index`, in place of another answer; without one when that option stood there. */
export function withPickedOption(draft: string, decision: SessionDecision, index: number): string {
  const picked = answerLine(decision, index)
  const others = withoutAnswer(draft, decision).trim()
  return draft.split("\n").includes(picked) ? others : [others, picked].filter(Boolean).join("\n\n")
}
