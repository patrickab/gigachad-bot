// How a picked answer travels: as a line of the user's message, which the backend reads (`ANSWER_ARROW` in `session_log.py`).
import type { SessionDecision } from "@/lib/domain/threads"

const answerPrefix = ({ code, question }: SessionDecision): string => `${code} ${question} → `

const OPTION_CODE = /^O\d+(?= )/

/** What can be picked: its options when they leave a choice, else what the kind its code names allows.
 * That is nothing for an open question (`Q2`), which the user answers in their own words. */
export function choicesOf({ code, options }: SessionDecision): string[] {
  if (options.length > 1) return options.map((option, index) => `O${index + 1} ${option}`)
  if (code.startsWith("Q")) return []
  return code.startsWith("A") ? ["Done"] : ["Yes", "No"]
}

/** The short name of a choice: its option's code when it has one. */
export const choiceLabel = (choice: string): string => OPTION_CODE.exec(choice)?.[0] ?? choice

/** The line that answers `decision` with `choice`. */
export const answerLine = (decision: SessionDecision, choice: string): string => `${answerPrefix(decision)}${choice}`

/** Whether `text` answers `decision`, whatever the choice. */
export const isAnswerTo = (decision: SessionDecision, text: string): boolean => text.startsWith(answerPrefix(decision))

/** The choice that a line of `text` answers `decision` with. */
export const choiceIn = (decision: SessionDecision, text: string): string | null =>
  text.split("\n").find((line) => isAnswerTo(decision, line))?.slice(answerPrefix(decision).length) ?? null

/** `draft` without its lines that answer `decision`; unchanged when it has none. */
export function withoutAnswer(draft: string, decision: SessionDecision): string {
  const lines = draft.split("\n")
  const others = lines.filter((line) => !isAnswerTo(decision, line))
  return others.length === lines.length ? draft : others.join("\n").trim()
}

/** `draft` with `decision` answered by `choice`, in place of another answer; without one when that choice stood there. */
export function withPicked(draft: string, decision: SessionDecision, choice: string): string {
  const picked = answerLine(decision, choice)
  const others = withoutAnswer(draft, decision).trim()
  return draft.split("\n").includes(picked) ? others : [others, picked].filter(Boolean).join("\n\n")
}
