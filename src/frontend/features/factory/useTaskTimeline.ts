// A task's timeline. Consumes the core's `tasks.timeline` (the task's session as entries, read on from a cursor),
// provides `useTaskTimeline` (the entries, read incrementally) and `groupTimeline` (the entries by round).
// - `useFactoryNotices` says when to read. It never runs two reads at once, which would append the same entries twice
import { useRef, useState } from "react"
import { RUNNING_FALLBACK_MS, useFactoryNotices } from "@/hooks/useFactoryNotices"
import { callFactory } from "@/lib/client"
import type { FactoryRoundTrigger, FactoryTimeline, FactoryTimelineData, FactoryTimelineEntry, FactoryUsage } from "@/lib/domain/factory"
import { errorMessage } from "@/lib/utils"

/** What ran in a round: a hook or gate, the review, the merge. */
export type TimelineStep = Extract<FactoryTimelineEntry, { kind: "gate" | "review" | "merge" }>

/** A message of the round's conversation: the user's or the coder's text, or the coder's question to the user. */
export type TimelineMessage = Extract<FactoryTimelineEntry, { kind: "coder" | "user" | "question" }>

export interface TimelineRound {
  round: number
  /** What opened the round, null when its `round` entry was not read. */
  trigger: FactoryRoundTrigger | null
  steps: TimelineStep[]
  /** What the user and the coder wrote in the round, the coder's questions too, in order. */
  messages: TimelineMessage[]
  /** The newest state recorded in the round. */
  state: FactoryTimelineData["state"] | null
}

export interface Timeline {
  rounds: TimelineRound[]
  /** Every review: tokens and dollars. */
  review: Pick<FactoryUsage, "input" | "output" | "cost">
}

/**
 * Group timeline entries in append order by round.
 *
 * - Gates, reviews and states join the round they name, a merge, a started task, a message and a question (they name
 *   none) the newest round: the extension records a round before the coder turn it opens, and an answer continues it
 * - A round's `state` is the last one written for it: the approval and the merge of a round stay in its group
 */
export function groupTimeline(entries: readonly FactoryTimelineEntry[]): Timeline {
  const rounds: TimelineRound[] = []
  const roundOf = (round: number): TimelineRound => {
    let group = rounds.find((candidate) => candidate.round === round)
    if (!group) {
      group = { round, trigger: null, steps: [], messages: [], state: null }
      rounds.push(group)
    }
    return group
  }
  const review: Timeline["review"] = { input: 0, output: 0, cost: 0 }
  for (const entry of entries) {
    switch (entry.kind) {
      case "coder":
      case "user":
      case "question":
        roundOf(rounds.at(-1)?.round ?? 1).messages.push(entry)
        break
      case "round":
        roundOf(entry.data.round).trigger = entry.data.trigger
        break
      case "gate":
        roundOf(entry.data.round).steps.push(entry)
        break
      case "review":
        roundOf(entry.data.round).steps.push(entry)
        review.input += entry.data.usage.input
        review.output += entry.data.usage.output
        review.cost += entry.data.usage.cost
        break
      case "merge":
        roundOf(rounds.at(-1)?.round ?? 0).steps.push(entry)
        break
      case "state":
        roundOf(entry.data.round).state = entry.data
        break
    }
  }
  return { rounds, review }
}

/**
 * The timeline of task `taskId`, in append order.
 *
 * - Reads all of it once, then on from the last answer's `next` on each news of the task's session `sessionId`, and on
 *   the slow fallback while `running`; nothing while the page is hidden or the app tab is not in front, one read when it
 *   shows again
 * - `sessionId` is empty until it is known: the timeline is read once all the same, its news are followed from then on
 * - `taskId` is fixed per mount: key the owner by task
 * - A failed read keeps the entries and sets `error`, the next successful one clears it
 */
export function useTaskTimeline(taskId: string, sessionId: string, running: boolean): { entries: FactoryTimelineEntry[]; error: string } {
  const [entries, setEntries] = useState<FactoryTimelineEntry[]>([])
  const [error, setError] = useState("")
  const cursorRef = useRef(0)

  const readOn = async () => {
    try {
      const answer = await callFactory<FactoryTimeline>("tasks.timeline", { id: taskId, since: cursorRef.current })
      cursorRef.current = answer.next
      if (answer.entries.length > 0) setEntries((known) => [...known, ...answer.entries])
      setError("")
    } catch (cause) {
      setError(errorMessage(cause, "Could not load the timeline"))
    }
  }
  useFactoryNotices(readOn, {
    topics: sessionId === "" ? [] : [`session:${sessionId}`],
    fallbackMs: running ? RUNNING_FALLBACK_MS : null,
  })

  return { entries, error }
}
